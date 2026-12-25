import { describe, expect, test } from '@jest/globals';

import { getInferhubNativeModel, getInferhubUpstreamRows, isInferhubClaudeModel, isInferhubGeminiModel } from '../public/scripts/inferhub.js';
import { deriveInferhubSessionId, getInferhubPriceHeaders, getInferhubUpstreamHeaders, isInferhubChatModel } from '../src/endpoints/backends/inferhub.js';

const models = [
    { id: 'claude-opus-5.5', owned_by: 'alias' },
    { id: 'claude-opus-5', owned_by: 'alias' },
    { id: 'cc/claude-opus-5-5', owned_by: 'cc', pricing: { official_in: 4, official_out: 20 } },
    { id: 'az/claude-opus-5-5', owned_by: 'az', pricing: { official_in: 5, official_out: 25 } },
    { id: 'az/claude-opus-5-5-fast', owned_by: 'az', pricing: { official_in: 8, official_out: 40 } },
    { id: 'kiro/claude-opus-5.5', owned_by: 'kiro', pricing: { official_in: 4, official_out: 20 } },
    { id: 'ag/gemini-3.8-flash-high', owned_by: 'ag', pricing: { official_in: 1, official_out: 3 } },
    { id: 'newhub/other', owned_by: 'newhub' },
];

describe('getInferhubNativeModel', () => {
    test.each([
        ['claude-opus-5.6', 'claude-opus-5-6'],
        ['cc/claude-opus-5-6', 'claude-opus-5-6'],
        ['kiro-sonnet-5.5', 'claude-sonnet-5-5'],
        ['kiro/claude-opus-4.6', 'claude-opus-4-6'],
        ['ag/gemini-3.8-flash-high', 'gemini-3.8-flash-high'],
        ['gemini-helium', 'gemini-helium'],
        ['fw/glm-5p3-flash', 'glm-5.3-flash'],
        ['mv/zai-glm-5-3', 'glm-5.3'],
        ['kcai/k3.1-pro', 'kimi-k3.1-pro'],
        ['cmc/moonshotai/Kimi-K3.1-Pro', 'kimi-k3.1-pro'],
        ['kiro-gpt-5.6-sol', 'gpt-5.6-sol'],
        ['mv/mistral-medium-3-5', 'mistral-medium-3.5'],
        ['ali/deepseek-v4-flash-0731', 'deepseek-v4-flash-0731'],
    ])('%s -> %s', (model, expected) => {
        // eslint-disable-next-line playwright/no-standalone-expect
        expect(getInferhubNativeModel(model)).toBe(expected);
    });

    test('selects the native endpoint', () => {
        expect(isInferhubClaudeModel('kiro-opus-5.5')).toBe(true);
        expect(isInferhubGeminiModel('ag/gemini-4-hydrogen')).toBe(true);
        expect(isInferhubClaudeModel('gpt-6-sol') || isInferhubGeminiModel('gpt-6-sol')).toBe(false);
    });
});

describe('InferHub catalog', () => {
    test('finds the upstreams of a bare name', () => {
        const getOwners = model => getInferhubUpstreamRows(model, models).map(row => row.owned_by);
        expect(getOwners('claude-opus-5.5')).toEqual(['cc', 'az']);
        expect(getOwners('kiro-opus-5.5')).toEqual(['kiro']);
        expect(getOwners('gemini-3.8-flash')).toEqual(['ag']);
        expect(getOwners('claude-opus-5')).toEqual([]);
    });

    test('hides media models', () => {
        expect(isInferhubChatModel({ id: 'gemini-2.5-flash-image' })).toBe(false);
        expect(isInferhubChatModel({ id: 'mai/muse-video-2.0', output_modality: 'video' })).toBe(false);
        expect(isInferhubChatModel({ id: 'gemini-4-argon' })).toBe(true);
        expect(isInferhubChatModel({ id: 'qwen3.8-omni-flash' })).toBe(true);
    });
});

describe('InferHub routing headers', () => {
    test('excludes every upstream that is not allowed', () => {
        const ignored = getInferhubUpstreamHeaders(['cc', 'ant'], models)['x-ignore-upstream'].split(',');
        expect(ignored).toEqual(expect.arrayContaining(['az', 'kiro', 'orca', 'cp', 'newhub']));
        expect(ignored).not.toContain('cc');
        expect(ignored).not.toContain('ant');
        expect(ignored).not.toContain('alias');
    });

    test('caps the price by the lowest official price', () => {
        expect(getInferhubPriceHeaders('claude-opus-5.5', 80, [], models)).toEqual({ 'x-max-input-price': '0.8', 'x-max-output-price': '4' });
        expect(getInferhubPriceHeaders('claude-opus-5.5', 80, ['az'], models)).toEqual({ 'x-max-input-price': '1', 'x-max-output-price': '5' });
        expect(getInferhubPriceHeaders('az/claude-opus-5-5-fast', 50, [], models)).toEqual({ 'x-max-input-price': '4', 'x-max-output-price': '20' });
    });

    test('rejects a discount without an official price', () => {
        expect(() => getInferhubPriceHeaders('gemini-4-argon', 50, [], models)).toThrow('gemini-4-argon');
    });

    test('derives an opaque session id', () => {
        const id = deriveInferhubSessionId('secret', 'user', 'chat');
        expect(id).toMatch(/^[a-f0-9]{32}$/);
        expect(deriveInferhubSessionId('secret', 'other', 'chat')).not.toBe(id);
    });
});
