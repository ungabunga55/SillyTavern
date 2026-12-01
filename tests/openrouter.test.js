import { describe, expect, test } from '@jest/globals';

process.env.SILLYTAVERN_ALLOWKEYSEXPOSURE = 'false';
const {
    getOpenRouterProviderNames,
    getOpenRouterOfferedServiceTiers,
    getOpenRouterServiceTierTags,
    applyOpenRouterServiceTier,
} = await import('../src/endpoints/openrouter.js');

describe('getOpenRouterProviderNames', () => {
    test('extracts unique providers for a selected model', () => {
        const response = {
            data: {
                endpoints: [
                    { provider_name: 'Google' },
                    { provider_name: 'Anthropic' },
                    { provider_name: 'Google' },
                    { provider_name: null },
                ],
            },
        };

        expect(getOpenRouterProviderNames(response, true)).toEqual(['Anthropic', 'Google']);
    });

    test('extracts all providers when no concrete model is selected', () => {
        const response = {
            data: [
                { name: 'Together' },
                { name: 'OpenAI' },
                { name: '' },
            ],
        };

        expect(getOpenRouterProviderNames(response, false)).toEqual(['OpenAI', 'Together']);
    });

    test('handles an unexpected response shape', () => {
        expect(getOpenRouterProviderNames({}, true)).toEqual([]);
    });
});

const endpoints = [
    { provider_name: 'OpenAI', tag: 'openai/flex', service_tier: 'flex' },
    { provider_name: 'OpenAI', tag: 'openai/priority', service_tier: 'priority' },
    { provider_name: 'OpenAI', tag: 'openai', service_tier: null },
    { provider_name: 'Google Vertex', tag: 'google-vertex/global/flex', service_tier: 'flex' },
    { provider_name: 'Azure', tag: 'azure', service_tier: null },
];

describe('OpenRouter service tiers', () => {
    test('lists offered non-standard tiers', () => {
        expect(getOpenRouterOfferedServiceTiers(endpoints)).toEqual(['flex', 'priority']);
    });

    test('gets tier tags in pinned provider order', () => {
        expect(getOpenRouterServiceTierTags(endpoints, 'flex', [])).toEqual(['openai/flex', 'google-vertex/global/flex']);
        expect(getOpenRouterServiceTierTags(endpoints, 'flex', ['Google Vertex', 'openai'])).toEqual(['google-vertex/global/flex', 'openai/flex']);
        expect(getOpenRouterServiceTierTags(endpoints, 'flex', ['Azure'])).toEqual([]);
    });

    test('ignores unknown or unset tiers', async () => {
        const bodyParams = {};
        await applyOpenRouterServiceTier({ openrouter_service_tier: 'scale' }, bodyParams);
        await applyOpenRouterServiceTier({ openrouter_service_tier: '' }, bodyParams);
        expect(bodyParams).toEqual({});
    });

    test('sends service_tier without touching routing when nothing is pinned', async () => {
        const bodyParams = {};
        await applyOpenRouterServiceTier({ openrouter_service_tier: 'priority', model: 'openai/gpt-5-mini' }, bodyParams);
        expect(bodyParams).toEqual({ service_tier: 'priority' });
    });

    test('disables fallbacks for strict tier routing', async () => {
        const bodyParams = {};
        await applyOpenRouterServiceTier({ openrouter_service_tier: 'flex', openrouter_service_tier_fallback: false, model: 'invalid' }, bodyParams);
        expect(bodyParams).toEqual({ service_tier: 'flex', provider: { allow_fallbacks: false } });
    });
});
