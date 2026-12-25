// Shared with the server (src/endpoints/backends/inferhub.js). Must not import browser-only modules.

/**
 * Display names of the InferHub upstreams by prefix.
 * @type {Record<string, string>}
 */
export const INFERHUB_UPSTREAMS = {
    ag: 'Antigravity',
    ali: 'Qwencloud/Alibaba',
    alicn: 'Qwencloud/Alibaba CN',
    alitp: 'Alibaba Token Plan',
    ant: 'Anthropic API',
    az: 'Azure AI Foundry',
    cb: 'CodeBuddy',
    cbcn: 'CodeBuddy CN',
    cc: 'Claude Code',
    cmc: 'Command Code',
    cp: 'ClinePass',
    cx: 'OpenAI Codex',
    ds: 'DeepSeek',
    fw: 'Fireworks AI',
    grok: 'Grok',
    kc: 'Kimi Code',
    kcai: 'Kimi Code (kimi.ai)',
    kiro: 'Kiro',
    mai: 'Meta AI',
    mimo: 'Xiaomi MiMo',
    mimotp: 'MiMo Token Plan',
    mm: 'MiniMax',
    mmcn: 'MiniMax CN',
    moon: 'Moonshot',
    mv: 'Mistral Vibe',
    oai: 'OpenAI API',
    ocg: 'OpenCode Go',
    orca: 'OrcaRouter',
    tctp: 'Tencent Token Plan',
    vtp: 'Vercel Token Pass',
    zai: 'Z.AI GLM Coding Plan',
};

/**
 * Converts an InferHub model id to the name used by the original provider.
 * Ids carry an upstream prefix and spell versions differently per upstream
 * (cc/claude-opus-5-5, claude-opus-5.5, kiro-opus-5.5, fw/glm-5p3, mv/zai-glm-5-3).
 * @param {string} model InferHub model id
 * @returns {string} Lower-cased native model id: dashed versions for Claude, dotted versions for the rest
 */
export function getInferhubNativeModel(model) {
    const name = (String(model || '').toLowerCase().trim().split('/').pop() || '')
        .replace(/^kiro-(?=(?:opus|sonnet|haiku|fable|mythos)-)/, 'claude-')
        .replace(/^kiro-/, '')
        .replace(/^zai-(?=glm-)/, '')
        .replace(/^(?=k\d)/, 'kimi-');

    if (/^claude[-.]/.test(name)) {
        return name.replace(/(\d)\.(\d)/g, '$1-$2');
    }

    return name
        .replace(/(\d)p(\d)/g, '$1.$2')
        .replace(/^((?:gemini|glm|deepseek|mistral(?:-[a-z]+)?|kimi)-[vk]?\d+)-(\d)(?=-|$)/, '$1.$2');
}

/**
 * Checks if an InferHub model uses the native Anthropic Messages endpoint.
 * @param {string} model InferHub model id
 * @returns {boolean} True for Claude models
 */
export function isInferhubClaudeModel(model) {
    return /^claude[-.]/.test(getInferhubNativeModel(model));
}

/**
 * Checks if an InferHub model uses the native Gemini generateContent endpoint.
 * @param {string} model InferHub model id
 * @returns {boolean} True for Gemini models
 */
export function isInferhubGeminiModel(model) {
    return /^gemini-/.test(getInferhubNativeModel(model));
}

/**
 * Finds the catalog rows of the upstreams that serve a model. Bare names carry no metadata of their own.
 * @param {string} model InferHub model id
 * @param {any[]} models Model catalog
 * @returns {any[]} Upstream rows of the model
 */
export function getInferhubUpstreamRows(model, models) {
    if (!Array.isArray(models)) {
        return [];
    }

    if (String(model).includes('/')) {
        return models.filter(row => row.id === model);
    }

    // Kiro models are only sold under their own kiro-* names.
    const isKiro = /^kiro-/i.test(model);
    const nativeModel = getInferhubNativeModel(model);
    return models.filter(row => String(row?.id).includes('/')
        && (row.owned_by === 'kiro') === isKiro
        && getInferhubNativeModel(row.id).replace(/^(gemini-.+)-(?:minimal|low|medium|high)$/, '$1') === nativeModel);
}
