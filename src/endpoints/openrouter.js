import express from 'express';
import fetch from 'node-fetch';
import mime from 'mime-types';
import { readSecret, SECRET_KEYS } from './secrets.js';
import { getOpenRouterHeaders } from '../constants.js';

export const router = express.Router();
const API_OPENROUTER = 'https://openrouter.ai/api/v1';
const SUPPORTED_OPENROUTER_IMAGE_FORMATS = new Set(['png', 'jpg', 'jpeg', 'webp']);
const MODEL_ENDPOINTS_CACHE_TTL_MS = 10 * 60 * 1000;
export const OPENROUTER_SERVICE_TIERS = Object.freeze(['default', 'flex', 'priority', 'ultrafast']);

/** @type {Map<string, {at: number, endpoints: any[]}>} */
const modelEndpointsCache = new Map();

/**
 * Fetches the endpoints of an OpenRouter model, cached for a few minutes.
 * The last known endpoints are returned if a refresh fails.
 * @param {string} model OpenRouter model ID, e.g. "openai/gpt-5-mini"
 * @returns {Promise<any[]|null>} Endpoints, or null if unavailable
 */
export async function getOpenRouterModelEndpoints(model) {
    const parts = String(model || '').split('/');
    if (parts.length !== 2 || parts.some(part => !part)) {
        return null;
    }

    const cached = modelEndpointsCache.get(model);
    if (cached && Date.now() - cached.at < MODEL_ENDPOINTS_CACHE_TTL_MS) {
        return cached.endpoints;
    }

    try {
        const response = await fetch(`${API_OPENROUTER}/models/${parts.map(encodeURIComponent).join('/')}/endpoints`, {
            method: 'GET',
            headers: { 'Accept': 'application/json' },
            signal: AbortSignal.timeout(5000),
        });

        if (!response.ok) {
            console.warn(`OpenRouter endpoints lookup for ${model} failed: ${response.status}`);
            return cached?.endpoints ?? null;
        }

        /** @type {any} */
        const data = await response.json();
        const endpoints = data?.data?.endpoints;
        if (!Array.isArray(endpoints)) {
            return cached?.endpoints ?? null;
        }

        modelEndpointsCache.set(model, { at: Date.now(), endpoints });
        return endpoints;
    } catch (error) {
        console.warn(`OpenRouter endpoints lookup for ${model} failed:`, error.message);
        return cached?.endpoints ?? null;
    }
}

/**
 * Lists the non-standard service tiers offered by a model's endpoints.
 * @param {any[]} endpoints Model endpoints
 * @returns {string[]} Service tiers
 */
export function getOpenRouterOfferedServiceTiers(endpoints) {
    return OPENROUTER_SERVICE_TIERS.filter(tier => tier !== 'default' && endpoints.some(e => e?.service_tier === tier));
}

/**
 * Gets endpoint tags of a service tier, limited to and ordered by the pinned providers, if any.
 * @param {any[]} endpoints Model endpoints
 * @param {string} tier Service tier
 * @param {string[]} providers Pinned provider names
 * @returns {string[]} Endpoint tags, e.g. ["openai/flex"]
 */
export function getOpenRouterServiceTierTags(endpoints, tier, providers) {
    const tierEndpoints = endpoints.filter(e => e?.service_tier === tier && typeof e.tag === 'string' && e.tag);
    const tags = providers.length === 0
        ? tierEndpoints.map(e => e.tag)
        : providers.flatMap(provider => tierEndpoints
            .filter(e => String(e.provider_name).toLowerCase() === String(provider).toLowerCase())
            .map(e => e.tag));
    return [...new Set(tags)];
}

/**
 * Applies the OpenRouter service tier to a chat completion request body.
 * The tier is sent as `service_tier`. Tier endpoints are also put first in the provider order when
 * providers are pinned, and the request is restricted to them when fallback is disabled.
 * @see https://openrouter.ai/docs/guides/features/service-tiers
 * @param {any} body Incoming request body
 * @param {Record<string, any>} bodyParams Outgoing body params
 */
export async function applyOpenRouterServiceTier(body, bodyParams) {
    const tier = String(body.openrouter_service_tier || '');
    if (!OPENROUTER_SERVICE_TIERS.includes(tier)) {
        return;
    }

    bodyParams.service_tier = tier;
    if (tier === 'default') {
        return;
    }

    const providers = Array.isArray(body.provider) ? body.provider : [];
    const fallback = body.openrouter_service_tier_fallback ?? true;
    if (providers.length === 0 && fallback) {
        return;
    }

    const endpoints = await getOpenRouterModelEndpoints(body.model);
    const tags = endpoints ? getOpenRouterServiceTierTags(endpoints, tier, providers) : [];
    bodyParams.provider ??= {};

    if (tags.length > 0) {
        bodyParams.provider.order = fallback ? [...new Set([...tags, ...providers])] : tags;
    }

    if (!fallback) {
        bodyParams.provider.allow_fallbacks = false;
    }
}

/**
 * Extracts a sorted list of unique provider names from an OpenRouter response.
 * @param {any} data OpenRouter response body
 * @param {boolean} useModelEndpoints Whether the response came from a model endpoints request
 * @returns {string[]} Provider names
 */
export function getOpenRouterProviderNames(data, useModelEndpoints) {
    const providers = useModelEndpoints ? data?.data?.endpoints : data?.data;

    return Array.isArray(providers)
        ? [...new Set(providers.map(provider => useModelEndpoints ? provider?.provider_name : provider?.name)
            .filter(name => typeof name === 'string' && name))]
            .sort((a, b) => a.localeCompare(b))
        : [];
}

router.post('/models/providers', async (req, res) => {
    try {
        const model = String(req.body?.model || '');
        const modelParts = model.split('/');
        const useModelEndpoints = model.includes('/');

        if (useModelEndpoints && (modelParts.length !== 2 || modelParts.some(part => !part))) {
            return res.sendStatus(400);
        }

        if (useModelEndpoints) {
            const endpoints = await getOpenRouterModelEndpoints(model);
            return res.json(endpoints ? getOpenRouterProviderNames({ data: { endpoints } }, true) : []);
        }

        const response = await fetch(`${API_OPENROUTER}/providers`, {
            method: 'GET',
            headers: {
                'Accept': 'application/json',
            },
        });

        if (!response.ok) {
            return res.json([]);
        }

        /** @type {any} */
        const data = await response.json();
        const providerNames = getOpenRouterProviderNames(data, false);

        return res.json(providerNames);
    } catch (error) {
        console.error(error);
        return res.sendStatus(500);
    }
});

router.post('/models/service-tiers', async (req, res) => {
    try {
        const endpoints = await getOpenRouterModelEndpoints(String(req.body?.model || ''));
        return endpoints ? res.json(getOpenRouterOfferedServiceTiers(endpoints)) : res.sendStatus(404);
    } catch (error) {
        console.error(error);
        return res.sendStatus(500);
    }
});

/**
 * Fetches and filters models from OpenRouter API based on modality criteria.
 * @param {string} endpoint - The API endpoint to fetch from
 * @param {string} inputModality - Required input modality
 * @param {string} outputModality - Required output modality
 * @param {((model: any) => any) | null} [mapFn=null] - Optional mapping function to transform the results
 * @returns {Promise<any[]>} Filtered and/or mapped models
 */
async function fetchModelsByModality(endpoint, inputModality, outputModality, mapFn = null) {
    const response = await fetch(`${API_OPENROUTER}${endpoint}?output_modalities=${encodeURIComponent(outputModality)}`, {
        method: 'GET',
        headers: { 'Accept': 'application/json' },
    });

    if (!response.ok) {
        console.warn('OpenRouter API request failed', response.statusText);
        return [];
    }

    /** @type {any} */
    const data = await response.json();

    if (!Array.isArray(data?.data)) {
        console.warn('OpenRouter API response was not an array');
        return [];
    }

    const filtered = data.data
        .filter(m => Array.isArray(m?.architecture?.input_modalities))
        .filter(m => m.architecture.input_modalities.includes(inputModality))
        .filter(m => Array.isArray(m?.architecture?.output_modalities))
        .filter(m => m.architecture.output_modalities.includes(outputModality))
        .sort((a, b) => a?.id && b?.id ? a.id.localeCompare(b.id) : 0);

    return typeof mapFn === 'function' ? filtered.map(mapFn) : filtered;
}

router.post('/models/multimodal', async (_req, res) => {
    try {
        const models = await fetchModelsByModality('/models', 'image', 'text', m => m.id);
        return res.json(models);
    } catch (error) {
        console.error(error);
        return res.sendStatus(500);
    }
});

router.post('/models/embedding', async (_req, res) => {
    try {
        const models = await fetchModelsByModality('/models', 'text', 'embeddings', m => ({ id: m.id, name: m.name }));
        return res.json(models);
    } catch (error) {
        console.error(error);
        return res.sendStatus(500);
    }
});

router.post('/models/image', async (req, res) => {
    try {
        const key = readSecret(req.user.directories, SECRET_KEYS.OPENROUTER);
        const headers = { 'Accept': 'application/json' };

        if (key) {
            headers['Authorization'] = `Bearer ${key}`;
        }

        const response = await fetch(`${API_OPENROUTER}/images/models`, {
            method: 'GET',
            headers,
        });

        if (!response.ok) {
            console.warn('OpenRouter image models request failed', response.statusText);
            return res.json([]);
        }

        /** @type {any} */
        const data = await response.json();

        if (!Array.isArray(data?.data)) {
            console.warn('OpenRouter image models response was not an array');
            return res.json([]);
        }

        const models = data.data
            .filter(m => Array.isArray(m?.architecture?.input_modalities))
            .filter(m => m.architecture.input_modalities.includes('text'))
            .filter(m => Array.isArray(m?.architecture?.output_modalities))
            .filter(m => m.architecture.output_modalities.includes('image'))
            .filter(m => !/(?:^|[-/])vector(?:$|[-/])/i.test(String(m?.id || '')))
            .sort((a, b) => a?.id && b?.id ? a.id.localeCompare(b.id) : 0)
            .map(m => ({
                value: m.id,
                text: m.name || m.id,
                supported_parameters: m.supported_parameters || {},
                supports_streaming: !!m.supports_streaming,
            }));

        return res.json(models);
    } catch (error) {
        console.error(error);
        return res.sendStatus(500);
    }
});

router.post('/credits', async (req, res) => {
    try {
        const key = readSecret(req.user.directories, SECRET_KEYS.OPENROUTER);

        if (!key) {
            console.warn('OpenRouter API key not found');
            return res.sendStatus(400);
        }

        const response = await fetch(`${API_OPENROUTER}/credits`, {
            method: 'GET',
            headers: {
                'Accept': 'application/json',
                'Authorization': `Bearer ${key}`,
            },
        });

        if (!response.ok) {
            console.warn('OpenRouter credits request failed', response.statusText);
            return res.sendStatus(500);
        }

        /** @type {any} */
        const data = await response.json();
        const totalCredits = data.data?.total_credits ?? 0;
        const totalUsage = data.data?.total_usage ?? 0;
        const remaining = totalCredits - totalUsage;

        return res.json({ remaining, total_credits: totalCredits, total_usage: totalUsage });
    } catch (error) {
        console.error(error);
        return res.sendStatus(500);
    }
});

router.post('/image/generate', async (req, res) => {
    try {
        const key = readSecret(req.user.directories, SECRET_KEYS.OPENROUTER);

        if (!key) {
            console.warn('OpenRouter API key not found');
            return res.status(400).json({ error: 'OpenRouter API key not found' });
        }

        console.debug('OpenRouter image generation request', req.body);

        const { model, prompt } = req.body;

        if (!model || !prompt) {
            return res.status(400).json({ error: 'Model and prompt are required' });
        }

        const requestBody = {
            model: model,
            prompt: prompt,
            n: 1,
        };

        if (req.body.aspect_ratio) {
            requestBody.aspect_ratio = req.body.aspect_ratio;
        }

        if (req.body.seed !== undefined) {
            requestBody.seed = req.body.seed;
        }

        const response = await fetch(`${API_OPENROUTER}/images`, {
            method: 'POST',
            headers: {
                ...getOpenRouterHeaders(req.body),
                'Content-Type': 'application/json',
                'Authorization': `Bearer ${key}`,
            },
            body: JSON.stringify(requestBody),
        });

        if (!response.ok) {
            console.warn('OpenRouter image generation failed', await response.text());
            return res.sendStatus(500);
        }

        /** @type {any} */
        const data = await response.json();

        const encodedImage = String(data?.data?.[0]?.b64_json || '');

        if (!encodedImage) {
            console.warn('No image data found in OpenRouter response', data);
            return res.sendStatus(500);
        }

        const dataUrlMatch = /^data:(.*);base64,(.*)$/.exec(encodedImage);
        const mediaType = data?.data?.[0]?.media_type;
        const mimeType = dataUrlMatch?.[1] || mediaType || 'image/png';
        const base64Data = dataUrlMatch?.[2] || encodedImage;
        const format = mime.extension(mimeType) || 'png';

        if (!base64Data) {
            console.warn('Invalid image data format', data);
            return res.sendStatus(500);
        }

        if (!SUPPORTED_OPENROUTER_IMAGE_FORMATS.has(format)) {
            console.warn('Unsupported OpenRouter image format', mimeType);
            return res.status(500).json({ error: `Unsupported image format: ${format}` });
        }

        const result = {
            format: format,
            image: base64Data,
        };

        return res.json(result);
    } catch (error) {
        console.error(error);
        return res.sendStatus(500);
    }
});
