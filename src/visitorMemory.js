/**
 * Pure visitor identity, name extraction, and facial expression classifiers
 * used by the Sibem frontend (and testable under Node without DOM/camera).
 */

const NOT_NAMES = new Set([
  'sim', 'nao', 'não', 'oi', 'ola', 'olá', 'tudo', 'bem', 'bom', 'boa', 'dia', 'tarde', 'noite',
  'legal', 'obrigado', 'obrigada', 'sibem', 'simbem', 'cibem', 'sybem', 'mcti', 'uff', 'lei', 'formpd', 'projeto', 'projetos',
  'empresa', 'empresas', 'quero', 'queria', 'gostaria', 'saber', 'como', 'qual', 'quais', 'quem', 'onde',
  'quando', 'quanto', 'porque', 'por', 'que', 'sobre', 'voce', 'você', 'ela', 'ele', 'eles', 'elas',
  'eu', 'tu', 'nos', 'nós', 'me', 'te', 'se', 'lhe', 'isso', 'isto', 'aqui', 'ali', 'la', 'lá',
  'nada', 'muito', 'pouco', 'mais', 'menos', 'certo', 'certa', 'ok', 'claro', 'talvez', 'triste', 'feliz',
  'alegre', 'verdade', 'verdadeiro', 'falso', 'mentira', 'correto', 'correta', 'incorreto',
  'ciencia', 'ciência', 'espaco', 'espaço', 'robo', 'robô', 'planeta',
  'ajudante', 'assistente', 'feira', 'inovacao', 'inovação', 'pesquisa', 'desenvolvimento',
  'brasil', 'governo', 'estande', 'brincar', 'desafio', 'pergunta', 'duvida', 'dúvida',
  'curiosidade', 'tecnologia', 'pessoal', 'gente', 'amigo', 'amiga', 'crianca', 'criança',
  'adulto', 'visitante', 'nome', 'chamo', 'chamar', 'meu', 'minha', 'seu', 'sua',
  'menina', 'menino', 'mulher', 'homem', 'fala', 'falo', 'falar', 'tenta', 'novo', 'nova',
  'historia', 'história', 'foguete', 'foguetes', 'netuno', 'marte', 'jupiter', 'saturno',
  'quiz', 'quizz', 'corrigindo', 'errado', 'errada', 'pronto', 'pronta', 'copilota', 'copiloto',
  'astronauta', 'desligar', 'ligar', 'entendeu', 'entendi', 'entendo', 'sabia', 'sei', 'acho', 'penso',
  'lembro', 'lembra', 'lembrar', 'esqueci', 'tenho', 'tinha', 'ter', 'estou', 'esta', 'está', 'estava',
  'tou', 'to', 'tô', 'ta', 'tá', 'sou', 'era', 'foi', 'ser', 'vou', 'vai', 'vamos', 'bora', 'vem', 'vim',
  'fui', 'posso', 'pode', 'poderia', 'preciso', 'gosto', 'adoro', 'amo', 'odeio', 'prefiro',
  'digo', 'disse', 'dizer', 'vejo', 'viu', 'ver', 'olho', 'olha', 'ouco', 'ouço', 'escuta',
  'faco', 'faço', 'fez', 'fazer', 'jogar', 'jogo', 'sair', 'parar', 'pular', 'continuar',
  'comecar', 'começar', 'concordo', 'discordo', 'acertei', 'errei', 'ganhei', 'perdi',
  'opcao', 'opção', 'alternativa', 'letra', 'resposta', 'primeira', 'segunda', 'terceira',
  'beleza', 'valeu', 'show', 'massa', 'bacana', 'otimo', 'ótimo', 'perfeito', 'desculpa',
  'perdao', 'perdão', 'espera', 'calma', 'pera', 'perai', 'agora', 'depois', 'antes',
  'hoje', 'ontem', 'amanha', 'amanhã', 'sempre', 'nunca', 'ja', 'já', 'ainda', 'so', 'só',
  'apenas', 'tambem', 'também', 'mal', 'pois', 'mas', 'porem', 'porém', 'entao', 'então',
  'tipo', 'assim', 'enfim', 'cara', 'mano', 'moca', 'moça', 'moco', 'moço', 'filha', 'filho',
  'foda', 'caramba', 'nossa', 'uau', 'ei', 'opa', 'eae', 'tchau', 'ate', 'até', 'obg',
  'este', 'esta', 'esse', 'essa', 'aquele', 'aquela', 'algo', 'alguem', 'alguém', 'ninguem', 'ninguém',
  'todo', 'toda', 'outro', 'outra', 'mesmo', 'mesma', 'snct', 'trl', 'formpd', 'programacao', 'programação',
  'tiranossauro', 'rex', 'estegossauro', 'dinossauro', 'dinossauros', 'baleia', 'sirius', 'lidar',
  'polvo', 'formiga', 'venus', 'vênus', 'terra', 'oceano', 'oceanos', 'vulcao', 'vulcão',
  'vulcoes', 'vulcões', 'urna', 'eletronica', 'eletrônica', 'microondas', 'penicilina', 'soro', 'cobra', 'cobras',
  'humano', 'humanos', 'seres', 'estrela', 'estrelas', 'vento', 'chuva', 'agua', 'água', 'gelo', 'som',
]);

const NAME_PREPOSITIONS = new Set(['da', 'de', 'di', 'do', 'das', 'dos', 'e']);

function normalizeToken(word) {
  return String(word || '')
    .toLowerCase()
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '');
}

function toTitleCaseName(raw) {
  return raw
    .split(/\s+/)
    .filter(Boolean)
    .map((part, idx) => {
      const lower = part.toLowerCase();
      if (idx > 0 && NAME_PREPOSITIONS.has(lower)) return lower;
      return lower.charAt(0).toUpperCase() + lower.slice(1);
    })
    .join(' ');
}

function validateCandidateName(candidate, { strictAllWords = false } = {}) {
  const cleaned = String(candidate || '')
    .replace(/[^A-Za-zÀ-ÖØ-öø-ÿ\s'-]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
  if (!cleaned) return '';

  const rawWords = cleaned.split(' ').filter(Boolean);
  const words = [];
  for (const w of rawWords) {
    const norm = normalizeToken(w);
    if (NAME_PREPOSITIONS.has(norm)) {
      if (words.length > 0 && !NAME_PREPOSITIONS.has(normalizeToken(words[words.length - 1]))) {
        words.push(w);
      }
      continue;
    }
    if (w.length < 2 || w.length > 18) {
      if (strictAllWords) return '';
      continue;
    }
    if (NOT_NAMES.has(norm)) {
      if (strictAllWords) return '';
      break;
    }
    words.push(w);
    if (words.length >= 4) break;
  }

  // Never leave a dangling preposition at the start or end (e.g. "Pedro de")
  while (words.length > 0 && NAME_PREPOSITIONS.has(normalizeToken(words[0]))) {
    words.shift();
  }
  while (words.length > 0 && NAME_PREPOSITIONS.has(normalizeToken(words[words.length - 1]))) {
    words.pop();
  }

  const substantiveCount = words.filter((w) => !NAME_PREPOSITIONS.has(normalizeToken(w))).length;
  if (substantiveCount === 0 || words.length > 4) return '';
  return toTitleCaseName(words.join(' '));
}

/**
 * Extracts a Brazilian Portuguese visitor name from spoken text, supporting
 * compound names with prepositions ("Pedra de Lua", "João Pedro da Silva")
 * and explicit corrections ("meu nome não é X, meu nome é Y").
 */
export function extractVisitorName(text, awaitingName = false) {
  const raw = String(text || '').trim();
  if (!raw || raw.length > 160) return '';

  // Remove negated segments like "meu nome não é Pedro de" without eating the subsequent "meu nome é..."
  const cleanedForIntro = raw.replace(
    /(?:o\s+meu\s+nome|meu\s+nome|eu)\s+n[aã]o\s+(?:[eé]|sou)\s+[\s\S]*?(?=(?:\bo\s+meu\s+nome\b|\bmeu\s+nome\b|\beu\s+me\s+chamo\b|\bme\s+chamo\b|\beu\s+sou\b|[,.;!?]|$))/gi,
    ' ',
  );

  const nameSpan = `([A-Za-zÀ-ÖØ-öø-ÿ'-]+(?:\\s+(?:(?:da|de|di|do|das|dos)\\s+)?[A-Za-zÀ-ÖØ-öø-ÿ'-]+){0,2})`;
  const introPatterns = [
    new RegExp(
      `(?:corrigindo[,\\s]*)?(?:o\\s+meu\\s+nome\\s+[eé]|meu\\s+nome\\s+[eé]|eu\\s+me\\s+chamo|me\\s+chamo|pode\\s+me\\s+chamar\\s+de)\\s+${nameSpan}`,
      'gi',
    ),
    new RegExp(
      `(?:^|[,.!?\\s])(?:oi|olá|ola|prazer)?[,\\s]*(?:eu\\s+)?sou\\s+(?:o|a)?\\s*${nameSpan}(?=[,.!?\\s]|$)`,
      'gi',
    ),
    new RegExp(
      `(?:^|[,.!?\\s])aqui\\s+[eé]\\s+(?:o|a)?\\s*${nameSpan}(?=[,.!?\\s]|$)`,
      'gi',
    ),
  ];

  // Also handle explicit negation-then-correction ("não é Pedro, é Pedra di Lua")
  const hasExplicitNegation = /(?:n[aã]o\s+(?:[eé]|sou)|errou\s+(?:o\s+)?meu\s+nome|corrigindo)/i.test(raw);
  if (hasExplicitNegation) {
    introPatterns.push(new RegExp(`(?:^|[,.;!?\\s])(?:mas\\s+)?[eé]\\s+${nameSpan}(?=[,.!?\\s]|$)`, 'gi'));
  }

  // Take the LAST valid match so corrections always win over earlier words
  let bestMatch = '';
  for (const re of introPatterns) {
    for (const match of cleanedForIntro.matchAll(re)) {
      if (!match?.[1]) continue;
      const trimmedClause = match[1].split(
        /\s+(?:e\s+(?:eu|quero|queria|gostaria|vim)|que|quero|queria|gostaria|vim|para|pra|mas|porque|por\s+favor)\b/i,
      )[0];
      const valid = validateCandidateName(trimmedClause);
      if (valid) bestMatch = valid;
    }
    if (bestMatch) return bestMatch;
  }

  if (awaitingName && !raw.includes('?') && !/\d/.test(raw)) {
    const firstChunk = raw
      .replace(/^(?:oi|olá|ola|e\s+a[ií]|tudo\s+bem|prazer|bom\s+dia|boa\s+tarde|boa\s+noite)[,!.\s]*/i, '')
      .split(/[,.;!?]|\s+(?:e\s+(?:eu|quero|gostaria)|quero|queria|gostaria|como|qual|quem|onde|sobre|me\s+fala|me\s+explica)\b/i)[0]
      .trim();
    const tokens = firstChunk.split(/\s+/).filter(Boolean);
    if (tokens.length >= 1 && tokens.length <= 3) {
      const valid = validateCandidateName(firstChunk, { strictAllWords: true });
      if (valid) return valid;
    }
  }

  return '';
}

const KNOWN_MALE_NAMES = new Set([
  'marcos', 'pedro', 'joao', 'lucas', 'luca', 'lucca', 'matheus', 'mateus', 'gabriel',
  'rafael', 'bruno', 'gustavo', 'thiago', 'tiago', 'diego', 'eduardo', 'aurelio', 'camilo',
  'paulo', 'guilherme', 'bernardo', 'enzo', 'miguel', 'arthur', 'artur', 'davi', 'david',
  'heitor', 'theo', 'gael', 'noah', 'daniel', 'felipe', 'vitor', 'victor', 'carlos', 'jose',
  'antonio', 'fernando', 'rodrigo', 'ricardo', 'andre', 'henrique', 'samuel', 'leonardo',
  'caio', 'murilo', 'benjamin', 'nicolas', 'lorenzo', 'vinicius', 'igor', 'yuri', 'renato',
  'marcelo', 'fabio', 'sergio', 'leandro', 'alexandre', 'danilo', 'diogo', 'breno', 'ryan',
]);

const KNOWN_FEMALE_NAMES = new Set([
  'pedra', 'peedra', 'valeria', 'maria', 'ana', 'claudia', 'julia', 'beatriz', 'alice',
  'helena', 'laura', 'sofia', 'sophia', 'manuela', 'isabela', 'isabella', 'luiza', 'luisa',
  'mariana', 'elka', 'gabriela', 'rafaela', 'camila', 'amanda', 'leticia', 'larissa',
  'fernanda', 'patricia', 'aline', 'bruna', 'carolina', 'caroline', 'daniela', 'eduarda',
  'eloa', 'esther', 'ester', 'giovanna', 'giovana', 'heloisa', 'isadora', 'livia', 'lorena',
  'luna', 'maite', 'melissa', 'milena', 'mirella', 'natalia', 'nicole', 'olivia', 'paula',
  'rebeca', 'sarah', 'sara', 'valentina', 'vitoria', 'yasmin', 'cecilia', 'clara', 'liz',
  'bianca', 'renata', 'simone', 'vanessa', 'juliana', 'tatiana', 'priscila', 'raquel', 'thais',
]);

/**
 * Infers visitor grammatical gender ('female' | 'male' | '') from explicit
 * self-references ("sou a Valéria", "sou menina") or well-known PT-BR first names.
 */
export function inferGenderFromTextOrName(text = '', name = '') {
  const raw = String(text || '').trim();
  if (raw) {
    if (/\b(?:sou\s+uma\s+menina|sou\s+menina|sou\s+mulher|sou\s+garota|me\s+chama\s+no\s+feminino|eu\s+sou\s+a\s+[A-ZÀ-Ýa-zà-ÿ]|aqui\s+[eé]\s+a\s+[A-ZÀ-Ýa-zà-ÿ])\b/i.test(raw)) {
      return 'female';
    }
    if (/\b(?:sou\s+um\s+menino|sou\s+menino|sou\s+homem|sou\s+garoto|me\s+chama\s+no\s+masculino|eu\s+sou\s+o\s+[A-ZÀ-Ýa-zà-ÿ]|aqui\s+[eé]\s+o\s+[A-ZÀ-Ýa-zà-ÿ])\b/i.test(raw)) {
      return 'male';
    }
  }
  const firstWord = normalizeToken(String(name || '').trim().split(/\s+/)[0] || '');
  if (!firstWord) return '';
  if (KNOWN_FEMALE_NAMES.has(firstWord)) return 'female';
  if (KNOWN_MALE_NAMES.has(firstWord)) return 'male';
  if (firstWord.length >= 4 && firstWord.endsWith('a') && !firstWord.endsWith('ista')) return 'female';
  if (firstWord.length >= 4 && firstWord.endsWith('o')) return 'male';
  return '';
}

function getPt(landmarks, idx) {
  const pt = landmarks?.[idx];
  return pt && Number.isFinite(pt.x) && Number.isFinite(pt.y) ? pt : null;
}

/**
 * Computes a scale- and roll-invariant 2D geometric signature from rigid facial
 * landmarks so returning fair visitors can be recognized locally in the browser.
 */
export function computeFaceDescriptor(landmarks) {
  const leOuter = getPt(landmarks, 33);
  const reOuter = getPt(landmarks, 263);
  const leInner = getPt(landmarks, 133);
  const reInner = getPt(landmarks, 362);
  const noseBridge = getPt(landmarks, 168);
  const noseTip = getPt(landmarks, 1);
  const subnasal = getPt(landmarks, 2);
  const leftCheek = getPt(landmarks, 234);
  const rightCheek = getPt(landmarks, 454);
  const chin = getPt(landmarks, 152);
  const forehead = getPt(landmarks, 10);
  const leftNose = getPt(landmarks, 98);
  const rightNose = getPt(landmarks, 327);

  if (
    !leOuter || !reOuter || !leInner || !reInner || !noseBridge || !noseTip ||
    !subnasal || !leftCheek || !rightCheek || !chin || !forehead || !leftNose || !rightNose
  ) {
    return null;
  }

  const dxEye = reOuter.x - leOuter.x;
  const dyEye = reOuter.y - leOuter.y;
  const eyeSpan = Math.hypot(dxEye, dyEye);
  if (eyeSpan < 0.025) return null;

  const midX = (leOuter.x + reOuter.x) * 0.5;
  const midY = (leOuter.y + reOuter.y) * 0.5;
  const cosA = dxEye / eyeSpan;
  const sinA = dyEye / eyeSpan;

  const project = (pt) => {
    const vx = (pt.x - midX) / eyeSpan;
    const vy = (pt.y - midY) / eyeSpan;
    // Rotate into eye-aligned frame
    return {
      x: vx * cosA + vy * sinA,
      y: -vx * sinA + vy * cosA,
    };
  };

  const pLeIn = project(leInner);
  const pReIn = project(reInner);
  const pNoseB = project(noseBridge);
  const pNoseT = project(noseTip);
  const pSub = project(subnasal);
  const pLc = project(leftCheek);
  const pRc = project(rightCheek);
  const pChin = project(chin);
  const pFore = project(forehead);
  const pLn = project(leftNose);
  const pRn = project(rightNose);

  const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
  const faceWidth = Math.max(0.5, dist(pLc, pRc));
  const faceHeight = Math.max(0.5, dist(pFore, pChin));

  return [
    dist(pLeIn, pReIn), // inner-canthal to outer-eye ratio
    dist(pNoseB, pNoseT), // nose bridge length
    dist(pNoseB, pSub), // midface nose height
    dist(pLn, pRn), // alar nose width
    faceWidth, // bizygomatic cheek width ratio
    faceHeight, // total vertical face ratio
    pChin.y, // lower face projection
    -pFore.y, // forehead height
    pLc.y - pRc.y, // slight asymmetry / cheek offset
    dist(pSub, pChin), // lower third height
    faceWidth / faceHeight, // facial aspect ratio
  ];
}

export function descriptorDistance(a, b) {
  if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length || a.length === 0) {
    return Number.POSITIVE_INFINITY;
  }
  let sq = 0;
  for (let i = 0; i < a.length; i += 1) {
    const d = a[i] - b[i];
    sq += d * d;
  }
  return Math.sqrt(sq / a.length);
}

export function cosineSimilarity(a, b) {
  if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length || a.length === 0) {
    return -1;
  }
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i += 1) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  const denom = Math.sqrt(normA * normB);
  return denom > 1e-8 ? dot / denom : -1;
}

/**
 * Extracts a lighting-invariant 16x16 face-patch appearance embedding (zero-mean unit-norm grayscale)
 * plus a 4-band RGB chromaticity signature (hairline, eyes/brows, cheeks, jaw/beard) from raw RGBA pixels.
 */
export function computeFaceAppearanceFromRgba(rgba, width = 16, height = 16) {
  if (!rgba || rgba.length < width * height * 4) return null;
  const total = width * height;
  const rawGray = new Array(total);
  let mean = 0;

  // 4 horizontal bands of height/4 rows each for hair/skin/glasses/beard chromaticity
  const bandSums = [
    { r: 0, g: 0, b: 0, l: 0, n: 0 },
    { r: 0, g: 0, b: 0, l: 0, n: 0 },
    { r: 0, g: 0, b: 0, l: 0, n: 0 },
    { r: 0, g: 0, b: 0, l: 0, n: 0 },
  ];

  for (let y = 0; y < height; y += 1) {
    const bandIdx = Math.min(3, Math.floor((y * 4) / height));
    for (let x = 0; x < width; x += 1) {
      const idx = (y * width + x) * 4;
      const r = rgba[idx];
      const g = rgba[idx + 1];
      const b = rgba[idx + 2];
      const luma = 0.299 * r + 0.587 * g + 0.114 * b;
      const pIdx = y * width + x;
      rawGray[pIdx] = luma;
      mean += luma;

      // Focus color statistics on central 75% width to avoid background bleed
      if (x >= Math.floor(width * 0.125) && x < Math.ceil(width * 0.875)) {
        const band = bandSums[bandIdx];
        band.r += r;
        band.g += g;
        band.b += b;
        band.l += luma;
        band.n += 1;
      }
    }
  }
  mean /= total;

  let normSq = 0;
  for (let i = 0; i < total; i += 1) {
    rawGray[i] -= mean;
    normSq += rawGray[i] * rawGray[i];
  }
  const norm = Math.sqrt(normSq);
  if (norm < 1e-4) return null;
  const gray = rawGray.map((v) => Math.round((v / norm) * 10000) / 10000);

  const color = [];
  for (const band of bandSums) {
    const n = Math.max(1, band.n);
    const mr = band.r / n;
    const mg = band.g / n;
    const mb = band.b / n;
    const rgbSum = Math.max(1, mr + mg + mb);
    color.push(
      Math.round((mr / rgbSum) * 10000) / 10000,
      Math.round((mg / rgbSum) * 10000) / 10000,
      Math.round((band.l / n / 255) * 10000) / 10000,
    );
  }

  return { gray, color };
}

export function updateRunningAppearance(existing, sample, alpha = 0.15) {
  if (!sample?.gray || !sample?.color) return existing || null;
  if (!existing?.gray || !existing?.color || existing.gray.length !== sample.gray.length) {
    return { gray: [...sample.gray], color: [...sample.color] };
  }
  const blendedGray = existing.gray.map((v, i) => v * (1 - alpha) + sample.gray[i] * alpha);
  let normSq = 0;
  for (let i = 0; i < blendedGray.length; i += 1) normSq += blendedGray[i] * blendedGray[i];
  const norm = Math.sqrt(normSq) || 1;
  const gray = blendedGray.map((v) => Math.round((v / norm) * 10000) / 10000);
  const color = existing.color.map((v, i) => Math.round((v * (1 - alpha) + sample.color[i] * alpha) * 10000) / 10000);
  return { gray, color };
}

/**
 * Maintains up to 5 distinct pose/lighting templates per visitor so natural head turns
 * and smiles stay recognized without false swaps.
 */
export function addAppearanceTemplate(templates = [], sample, maxTemplates = 5) {
  if (!sample?.gray || !sample?.color) return Array.isArray(templates) ? templates : [];
  const list = Array.isArray(templates) ? templates.filter((t) => t?.gray && t?.color) : [];
  if (list.length === 0) return [{ gray: [...sample.gray], color: [...sample.color] }];
  // Only append a new pose template if it is meaningfully distinct from existing ones (but still same person)
  let maxSim = -1;
  for (const t of list) {
    const sim = cosineSimilarity(sample.gray, t.gray);
    if (sim > maxSim) maxSim = sim;
  }
  if (maxSim >= 0.92) return list;
  const next = [...list, { gray: [...sample.gray], color: [...sample.color] }];
  return next.length > maxTemplates ? next.slice(-maxTemplates) : next;
}

function bestAppearanceMatch(sampleApp, profile) {
  if (!sampleApp?.gray || !sampleApp?.color) return null;
  const candidates = [];
  if (Array.isArray(profile?.appearances)) {
    for (const a of profile.appearances) {
      if (a?.gray?.length === sampleApp.gray.length && a?.color?.length === sampleApp.color.length) {
        candidates.push(a);
      }
    }
  }
  if (profile?.appearance?.gray?.length === sampleApp.gray.length) {
    candidates.push(profile.appearance);
  }
  if (candidates.length === 0) return null;

  let bestGraySim = -1;
  let bestColorDist = Number.POSITIVE_INFINITY;
  for (const cand of candidates) {
    const gSim = cosineSimilarity(sampleApp.gray, cand.gray);
    const cDist = descriptorDistance(sampleApp.color, cand.color);
    if (gSim > bestGraySim) {
      bestGraySim = gSim;
      bestColorDist = cDist;
    }
  }
  return { graySim: bestGraySim, colorDist: bestColorDist };
}

export function compareBiometricIdentity(sample, profile) {
  if (!sample || !profile) return { match: false, score: -1, reason: 'missing' };

  // Hard vetoes: only veto on gender when the profile gender is confirmed/manual or matches clearly,
  // and always veto child vs adult mismatches!
  const sGender = sample.gender === 'female' || sample.gender === 'male' ? sample.gender : '';
  const pGender = profile.gender === 'female' || profile.gender === 'male' ? profile.gender : '';
  if (sGender && pGender && sGender !== pGender && (profile.genderManual || sample.genderConfident)) {
    return { match: false, score: -1, reason: 'gender_mismatch' };
  }
  const sAud = sample.audience === 'child' || sample.audience === 'adult' ? sample.audience : '';
  const pAud = profile.audience === 'child' || profile.audience === 'adult' ? profile.audience : '';
  if (sAud && pAud && sAud !== pAud) {
    return { match: false, score: -1, reason: 'audience_mismatch' };
  }

  const geoDist =
    sample.descriptor && profile.descriptor ? descriptorDistance(sample.descriptor, profile.descriptor) : 0.08;

  const appBest = bestAppearanceMatch(sample.appearance, profile);
  if (appBest) {
    const { graySim, colorDist } = appBest;
    const genderPenalty = sGender && pGender && sGender !== pGender ? 0.14 : 0;
    const score = graySim - colorDist * 0.6 - geoDist * 0.7 - genderPenalty;
    const match =
      !(sGender && pGender && sGender !== pGender) &&
      graySim >= 0.74 &&
      colorDist <= 0.18 &&
      geoDist <= 0.12;
    return { match, score, graySim, colorDist, geoDist, reason: match ? 'biometric_ok' : 'appearance_mismatch' };
  }

  // Strict geometry-only fallback
  const match = !(sGender && pGender && sGender !== pGender) && geoDist <= 0.065;
  return { match, score: 1 - geoDist * 5, geoDist, reason: match ? 'geo_ok' : 'geo_mismatch' };
}

/**
 * Conservative foreground continuity check: tolerates natural head turns, smiles, glasses glare,
 * and talking motion so Sibem NEVER falsely interrupts the active visitor, while still catching
 * a genuine different person stepping into foreground.
 */
export function isSameForegroundPerson(sample, currentProfile) {
  if (!sample || !currentProfile) return true;

  const sAud = sample.audience === 'child' || sample.audience === 'adult' ? sample.audience : '';
  const pAud = currentProfile.audience === 'child' || currentProfile.audience === 'adult' ? currentProfile.audience : '';
  if (sAud && pAud && sAud !== pAud) return false;

  const geoDist =
    sample.descriptor && currentProfile.descriptor
      ? descriptorDistance(sample.descriptor, currentProfile.descriptor)
      : 0;

  const appBest = bestAppearanceMatch(sample.appearance, currentProfile);
  if (appBest) {
    const { graySim, colorDist } = appBest;
    // Clearly different face only when appearance drops sharply OR both appearance + color/geometry diverge together
    if (graySim < 0.54) return false;
    if (graySim < 0.64 && (colorDist > 0.21 || geoDist > 0.13)) return false;
    return true;
  }

  return geoDist <= 0.14;
}

export function matchVisitorProfile(profiles, descriptor, opts = {}) {
  if (!Array.isArray(profiles) || profiles.length === 0) return null;
  const sample =
    typeof opts === 'number'
      ? { descriptor }
      : {
          descriptor,
          appearance: opts?.appearance || null,
          gender: opts?.gender || '',
          audience: opts?.audience || '',
        };
  if (!sample.descriptor && !sample.appearance) return null;

  let best = null;
  let bestRes = null;
  let secondBestScore = -Infinity;

  for (const profile of profiles) {
    if (!profile?.descriptor && !profile?.appearance) continue;
    const res = compareBiometricIdentity(sample, profile);
    if (!res.match) continue;
    if (!bestRes || res.score > bestRes.score) {
      if (bestRes) secondBestScore = Math.max(secondBestScore, bestRes.score);
      best = profile;
      bestRes = res;
    } else {
      secondBestScore = Math.max(secondBestScore, res.score);
    }
  }

  if (best && bestRes) {
    // Reject ambiguous ties between two different saved profiles
    if (secondBestScore > -Infinity && bestRes.score - secondBestScore < 0.025) {
      return null;
    }
    return { profile: best, distance: bestRes.geoDist ?? 0, score: bestRes.score, graySim: bestRes.graySim ?? null };
  }
  return null;
}

export function updateRunningDescriptor(existing, sample, alpha = 0.2) {
  if (!Array.isArray(sample)) return existing;
  if (!Array.isArray(existing) || existing.length !== sample.length) return [...sample];
  return existing.map((v, i) => v * (1 - alpha) + sample[i] * alpha);
}

/**
 * Classifies sustained facial expressions from MediaPipe FaceLandmarker blendshapes
 * covering alegria/felicidade (joy), sorriso (smile), tristeza (sadness), and surpresa (surprise).
 */
export function classifyFaceExpression(blendshapes = []) {
  const scoreMap = new Map();
  for (const cat of blendshapes) {
    if (cat?.categoryName) scoreMap.set(cat.categoryName, Number(cat.score || 0));
  }
  const get = (name) => scoreMap.get(name) || 0;

  const smileAvg = (get('mouthSmileLeft') + get('mouthSmileRight')) * 0.5;
  const cheekSq = (get('cheekSquintLeft') + get('cheekSquintRight')) * 0.5;
  const eyeSq = (get('eyeSquintLeft') + get('eyeSquintRight')) * 0.5;
  const frownAvg = (get('mouthFrownLeft') + get('mouthFrownRight')) * 0.5;
  const browInnerUp = get('browInnerUp');
  const browOuterUp = (get('browOuterUpLeft') + get('browOuterUpRight')) * 0.5;
  const eyeWide = (get('eyeWideLeft') + get('eyeWideRight')) * 0.5;
  const jawOpen = get('jawOpen');

  const joyScore = smileAvg * 0.6 + ((cheekSq + eyeSq) * 0.5) * 0.4;
  const sadnessScore = frownAvg * 0.65 + browInnerUp * 0.35;
  const surpriseScore = Math.max(browOuterUp, eyeWide) * 0.55 + jawOpen * 0.45;

  let expression = '';
  if (smileAvg >= 0.7 && (cheekSq + eyeSq) * 0.5 >= 0.24 && frownAvg < 0.25) {
    expression = 'joy';
  } else if (frownAvg >= 0.38 && browInnerUp >= 0.22 && smileAvg < 0.18) {
    expression = 'sadness';
  } else if ((browOuterUp >= 0.48 || eyeWide >= 0.44) && jawOpen >= 0.3 && smileAvg < 0.35 && frownAvg < 0.35) {
    expression = 'surprise';
  } else if (smileAvg >= 0.64 && frownAvg < 0.25) {
    expression = 'smile';
  }

  return {
    expression,
    smileAvg,
    joyScore,
    sadnessScore,
    surpriseScore,
  };
}
