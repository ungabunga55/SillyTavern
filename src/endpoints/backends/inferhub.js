import { createHmac } from 'node:crypto';
import fetch from 'node-fetch';

import { INFERHUB_UPSTREAMS, getInferhubUpstreamRows } from '../../../public/scripts/inferhub.js';

export const API_INFERHUB = 'https://api.inferhub.dev';

const INFERHUB_SESSION_HMAC_CONTEXT = 'SillyTavern InferHub session id v1';
const CATALOG_TTL = 10 * 60 * 1000;
const MEDIA_ALIAS_REGEX = /(?:^|-)(?:image|video|imagine|t2v|i2v|r2v)(?:-|$)|^(?:gemini-omni|nano-banana|wan|veo|seedance|seedream|flux|hailuo|happy-?horse|ideogram|kling|sora|krea|ltxv|lucid|motion_|phoenix|recraft)|^(?:anime-xl|kino-xl|lightning-xl|concept-art|graphic-design|illustrative-albedo|lifelike-vision|portrait-perfect|stock-photography)$/;

/** @type {{models: any[], timestamp: number}} */
let catalog = { models: [], timestamp: 0 };

/**
 * Checks whether an InferHub catalog row is a text model. Bare names don't declare their output modality.
 * @param {Record<string, any>} model Catalog row
 * @returns {boolean} True if the model can be used for chat completions
 */
export function isInferhubChatModel(model) {
    const id = String(model?.id || '').toLowerCase();
    if (!id) {
        return false;
    }

    return model.output_modality ? model.output_modality === 'text' : !MEDIA_ALIAS_REGEX.test(id.split('/').pop());
}

/**
 * Gets the public model catalog. A stale copy is used when InferHub can't be reached.
 * @returns {Promise<any[]>} Catalog rows, empty if the catalog was never loaded
 */
async function getInferhubCatalog() {
    if (Date.now() - catalog.timestamp > CATALOG_TTL) {
        try {
            const response = await fetch(`${API_INFERHUB}/v1/models`, { signal: AbortSignal.timeout(10000) });
            /** @type {any} */
            const data = response.ok ? await response.json() : null;
            if (!Array.isArray(data?.data)) {
                throw new Error(`Unexpected response: ${response.status}`);
            }
            catalog = { models: data.data, timestamp: Date.now() };
        } catch (error) {
            console.warn('Unable to load the InferHub model catalog:', error.message);
        }
    }

    return catalog.models;
}

/**
 * Derives an opaque session id, which keeps a chat on the provider that holds its prompt cache.
 * @param {string} secret Server cookie secret
 * @param {string} userHandle Local user handle
 * @param {string} chatId Local chat identifier
 * @returns {string} Session id
 */
export function deriveInferhubSessionId(secret, userHandle, chatId) {
    const hmacKey = createHmac('sha256', secret).update(INFERHUB_SESSION_HMAC_CONTEXT).digest();
    return createHmac('sha256', hmacKey).update(userHandle).update('\0').update(chatId).digest('hex').slice(0, 32);
}

/**
 * Gets the header that restricts a request to the allowed upstreams.
 * InferHub only takes a list of upstreams to skip, so all others are excluded. The catalog omits upstreams
 * without active offers, so the built-in list is excluded as well.
 * @param {string[]} allowed Allowed upstream prefixes
 * @param {any[]} models Model catalog
 * @returns {Record<string, string>} Request headers
 */
export function getInferhubUpstreamHeaders(allowed, models) {
    const upstreams = new Set(Object.keys(INFERHUB_UPSTREAMS));
    for (const { owned_by: upstream } of models) {
        if (upstream !== 'alias' && /^[a-z0-9_-]+$/.test(upstream)) {
            upstreams.add(upstream);
        }
    }

    return { 'x-ignore-upstream': [...upstreams].filter(x => !allowed.includes(x)).join(',') };
}

/**
 * Gets the headers that cap the price of a request at a discount from the official price.
 * @param {string} model InferHub model id
 * @param {number} discount Minimum discount in percent
 * @param {string[]} allowed Allowed upstream prefixes, empty for all
 * @param {any[]} models Model catalog
 * @returns {Record<string, string>} Request headers
 * @throws {Error} If the official price is unknown
 */
export function getInferhubPriceHeaders(model, discount, allowed, models) {
    const rows = getInferhubUpstreamRows(model, models).filter(row => row.pricing?.official_in > 0 && row.pricing?.official_out > 0);
    const allowedRows = rows.filter(row => allowed.includes(row.owned_by));
    const pricedRows = allowedRows.length > 0 ? allowedRows : rows;
    if (pricedRows.length === 0) {
        throw new Error(`InferHub minimum discount can't be applied: no official price is listed for ${model}.`);
    }

    // Upstreams can list different official prices. The lowest one guarantees the discount on all of them.
    const getCap = (key) => String(Number((Math.min(...pricedRows.map(row => row.pricing[key])) * (1 - discount / 100)).toFixed(6)));
    return { 'x-max-input-price': getCap('official_in'), 'x-max-output-price': getCap('official_out') };
}

/**
 * Gets the InferHub routing headers for a request.
 * @param {Record<string, any>} body Request body from the client
 * @param {string} userHandle Local user handle
 * @param {string} secret Server cookie secret
 * @returns {Promise<Record<string, string>>} Extra request headers
 */
export async function getInferhubHeaders(body, userHandle, secret) {
    const model = String(body.model || '');
    // A prefixed id (cc/claude-opus-5-5) already names its upstream.
    const allowed = Array.isArray(body.inferhub_providers) && !model.includes('/')
        ? body.inferhub_providers.map(x => String(x).toLowerCase())
        : [];
    const discount = Number(body.inferhub_min_discount);
    const hasDiscount = Number.isInteger(discount) && discount > 0 && discount < 100;
    const models = allowed.length > 0 || hasDiscount ? await getInferhubCatalog() : [];

    return {
        ...(allowed.length > 0 ? getInferhubUpstreamHeaders(allowed, models) : {}),
        ...(hasDiscount ? getInferhubPriceHeaders(model, discount, allowed, models) : {}),
        ...(typeof body.chat_id === 'string' && body.chat_id ? { 'X-Session-Id': deriveInferhubSessionId(secret, userHandle, body.chat_id.slice(0, 512)) } : {}),
    };
}
