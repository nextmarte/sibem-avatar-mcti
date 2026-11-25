/**
 * Brazilian Portuguese TTS phonetic normalizer & exhibition STT noise filter
 * used by Sibem (UFF • MCTI • 23ª SNCT).
 */

const PT_UNITS = [
  'zero', 'um', 'dois', 'três', 'quatro', 'cinco', 'seis', 'sete', 'oito', 'nove',
  'dez', 'onze', 'doze', 'treze', 'catorze', 'quinze', 'dezesseis', 'dezessete', 'dezoito', 'dezenove',
];
const PT_TENS = ['', '', 'vinte', 'trinta', 'quarenta', 'cinquenta', 'sessenta', 'setenta', 'oitenta', 'noventa'];
const PT_HUNDREDS = [
  '', 'cento', 'duzentos', 'trezentos', 'quatrocentos', 'quinhentos',
  'seiscentos', 'setecentos', 'oitocentos', 'novecentos',
];
const PT_ORDINAL_UNITS_M = [
  '', 'primeiro', 'segundo', 'terceiro', 'quarto', 'quinto', 'sexto', 'sétimo', 'oitavo', 'nono',
];
const PT_ORDINAL_UNITS_F = [
  '', 'primeira', 'segunda', 'terceira', 'quarta', 'quinta', 'sexta', 'sétima', 'oitava', 'nona',
];
const PT_ORDINAL_TENS_M = [
  '', 'décimo', 'vigésimo', 'trigésimo', 'quadragésimo', 'quinquagésimo',
  'sexagésimo', 'septuagésimo', 'octogésimo', 'nonagésimo',
];
const PT_ORDINAL_TENS_F = [
  '', 'décima', 'vigésima', 'trigésima', 'quadragésima', 'quinquagésima',
  'sexagésima', 'septuagésima', 'octogésima', 'nonagésima',
];
const PT_MONTHS = [
  '', 'janeiro', 'fevereiro', 'março', 'abril', 'maio', 'junho',
  'julho', 'agosto', 'setembro', 'outubro', 'novembro', 'dezembro',
];
const PT_FRACTION_DENOM_SING = {
  2: 'meio', 3: 'terço', 4: 'quarto', 5: 'quinto',
  6: 'sexto', 7: 'sétimo', 8: 'oitavo', 9: 'nono', 10: 'décimo',
};
const PT_FRACTION_DENOM_PLUR = {
  2: 'meios', 3: 'terços', 4: 'quartos', 5: 'quintos',
  6: 'sextos', 7: 'sétimos', 8: 'oitavos', 9: 'nonos', 10: 'décimos',
};

function ptNumberUnder1000(n) {
  const num = Math.floor(Math.abs(n));
  if (num < 20) return PT_UNITS[num];
  if (num < 100) {
    const t = Math.floor(num / 10);
    const u = num % 10;
    return u ? `${PT_TENS[t]} e ${PT_UNITS[u]}` : PT_TENS[t];
  }
  if (num === 100) return 'cem';
  const h = Math.floor(num / 100);
  const rem = num % 100;
  return rem ? `${PT_HUNDREDS[h]} e ${ptNumberUnder1000(rem)}` : PT_HUNDREDS[h];
}

export function ptIntegerToWords(n) {
  const num = Math.floor(Math.abs(Number(n) || 0));
  if (num < 1000) return ptNumberUnder1000(num);
  if (num < 1_000_000) {
    const k = Math.floor(num / 1000);
    const rem = num % 1000;
    const prefix = k === 1 ? 'mil' : `${ptNumberUnder1000(k)} mil`;
    if (!rem) return prefix;
    const joiner = rem < 100 || rem % 100 === 0 ? ' e ' : ' ';
    return `${prefix}${joiner}${ptNumberUnder1000(rem)}`;
  }
  return String(num);
}

export function ptOrdinalToWords(n, feminine = false) {
  const num = Math.floor(Number(n) || 0);
  if (num <= 0 || num > 99) return ptIntegerToWords(num);
  const t = Math.floor(num / 10);
  const u = num % 10;
  const tensWord = feminine ? PT_ORDINAL_TENS_F[t] : PT_ORDINAL_TENS_M[t];
  const unitWord = feminine ? PT_ORDINAL_UNITS_F[u] : PT_ORDINAL_UNITS_M[u];
  return [tensWord, unitWord].filter(Boolean).join(' ');
}

export function ptHourToWords(hourRaw, minRaw = '') {
  const h = Number(hourRaw);
  const m = minRaw ? Number(minRaw) : 0;
  if (!Number.isFinite(h) || h < 0 || h > 23) return `${hourRaw}h${minRaw}`;
  let hWord;
  if (h === 0) hWord = 'meia-noite';
  else if (h === 1) hWord = 'uma';
  else if (h === 2) hWord = 'duas';
  else if (h === 21) hWord = 'vinte e uma';
  else if (h === 22) hWord = 'vinte e duas';
  else hWord = ptIntegerToWords(h);

  if (!m) {
    if (h === 0) return 'meia-noite';
    return h === 1 ? 'uma hora' : `${hWord} horas`;
  }
  if (m === 30) {
    if (h === 0) return 'meia-noite e meia';
    return `${hWord} e meia`;
  }
  const mWord = ptIntegerToWords(m);
  if (h === 0) return `meia-noite e ${mWord}`;
  const unit = h === 1 ? 'hora' : 'horas';
  return `${hWord} ${unit} e ${mWord}`;
}

export function ptFractionToWords(numRaw, denRaw) {
  const n = Number(numRaw);
  const d = Number(denRaw);
  if (!Number.isFinite(n) || !Number.isFinite(d) || d <= 0) return `${numRaw}/${denRaw}`;
  if (n === d) return `${ptIntegerToWords(n)} de ${ptIntegerToWords(d)}`;
  if (d >= 2 && d <= 10) {
    const denom = n === 1 ? PT_FRACTION_DENOM_SING[d] : PT_FRACTION_DENOM_PLUR[d];
    return `${ptIntegerToWords(n)} ${denom}`;
  }
  return `${ptIntegerToWords(n)} sobre ${ptIntegerToWords(d)}`;
}

export function ptDateToWords(dayRaw, monthRaw, yearRaw = '') {
  const d = Number(dayRaw);
  const m = Number(monthRaw);
  if (!Number.isFinite(d) || d < 1 || d > 31 || !Number.isFinite(m) || m < 1 || m > 12) {
    return yearRaw ? `${dayRaw}/${monthRaw}/${yearRaw}` : `${dayRaw}/${monthRaw}`;
  }
  const dWord = d === 1 ? 'primeiro' : ptIntegerToWords(d);
  const mWord = PT_MONTHS[m];
  if (yearRaw && /^\d{4}$/.test(yearRaw)) {
    return `${dWord} de ${mWord} de ${ptIntegerToWords(Number(yearRaw))}`;
  }
  return `${dWord} de ${mWord}`;
}

export function ptDecimalToWords(intStr, decStr) {
  const intNum = Number(String(intStr).replace(/\./g, ''));
  const decClean = String(decStr || '').trim();
  const intWord = ptIntegerToWords(intNum);
  if (!decClean) return intWord;
  if (decClean.length <= 2 && !decClean.startsWith('0')) {
    return `${intWord} vírgula ${ptIntegerToWords(Number(decClean))}`;
  }
  const digits = decClean.split('').map((ch) => PT_UNITS[Number(ch)] || ch).join(' ');
  return `${intWord} vírgula ${digits}`;
}

export function normalizePortugueseForTts(raw) {
  let s = String(raw || '');
  if (!s.trim()) return '';

  // Clean markdown / symbols while preserving natural sentence punctuation
  s = s
    .replace(/[*_`#<>]/g, ' ')
    .replace(/[“”"]/g, '')
    .replace(/\s+[—–]\s+/g, ', ')
    .replace(/\s+-\s+(?=[A-Za-zÀ-ÖØ-öø-ÿ])/g, ', ');

  // Specific Brazilian law citation before general date/number rules
  s = s.replace(/\b11\.196\/2005\b/g, 'onze mil, cento e noventa e seis, de dois mil e cinco');
  s = s.replace(/\bn[º°]\s*/gi, 'número ');

  // Roman numerals in SNCT / seminar titles
  s = s
    .replace(/\bIII\s+(Semin[áa]rio|Encontro|Congresso|Simp[óo]sio)\b/g, 'Terceiro $1')
    .replace(/\bII\s+(Semin[áa]rio|Encontro|Congresso|Simp[óo]sio)\b/g, 'Segundo $1')
    .replace(/\bI\s+(Semin[áa]rio|Encontro|Congresso|Simp[óo]sio)\b/g, 'Primeiro $1');

  // Time ranges like "9h30 - 17h" or "9h - 17h" or "14:30 - 16:30"
  s = s.replace(
    /\b(\d{1,2})h(\d{2})?\s*[-–]\s*(\d{1,2})h(\d{2})?\b/gi,
    (_, h1, m1, h2, m2) => `${ptHourToWords(h1, m1 || '')} às ${ptHourToWords(h2, m2 || '')}`,
  );
  s = s.replace(
    /\b(\d{1,2}):(\d{2})\s*[-–]\s*(\d{1,2}):(\d{2})\b/g,
    (_, h1, m1, h2, m2) => `${ptHourToWords(h1, m1)} às ${ptHourToWords(h2, m2)}`,
  );

  // Standalone hours like "14h30", "17h", "23h26", "09:30"
  s = s.replace(/\b(\d{1,2})h(\d{2})\b/gi, (_, h, m) => ptHourToWords(h, m));
  s = s.replace(/\b(\d{1,2})h\b/gi, (_, h) => ptHourToWords(h, ''));
  s = s.replace(/\b([01]?\d|2[0-3]):([0-5]\d)\b/g, (_, h, m) => ptHourToWords(h, m));

  // Dates DD/MM/YYYY (always a date)
  s = s.replace(/\b(\d{1,2})\/(\d{1,2})\/(\d{4})\b/g, (_, d, m, y) => ptDateToWords(d, m, y));
  // Explicit date-context DD/MM (e.g. "dia 5/3", "terça (24/11)", "de 24/11 a 29/11")
  s = s.replace(
    /(\b(?:dia|dias|em|até|ate|entre|abertura|encerramento|segunda(?:-feira)?|ter[çc]a(?:-feira)?|quarta(?:-feira)?|quinta(?:-feira)?|sexta(?:-feira)?|s[áa]bado|domingo)\s*\(?)(\d{1,2})\/(0?[1-9]|1[0-2])\b/gi,
    (_, prefix, d, m) => `${prefix}${ptDateToWords(d, m)}`,
  );
  // 2-digit DD/MM dates like "24/11", "05/03", "29/11" (skip equal pairs like "10/10" which are scores!)
  s = s.replace(/\b(0[1-9]|[12]\d|3[01])\/(0[1-9]|1[0-2])\b/g, (_, d, m) =>
    Number(d) === Number(m) ? `${ptIntegerToWords(Number(d))} de ${ptIntegerToWords(Number(m))}` : ptDateToWords(d, m),
  );
  // Scores like "3/3 passos" or "2/3 passos"
  s = s.replace(
    /\b(\d{1,2})\/(\d{1,2})(\s+(?:passos|etapas|pontos|perguntas|rodadas|acertos|estrelas))\b/gi,
    (_, a, b, tail) => `${ptIntegerToWords(Number(a))} de ${ptIntegerToWords(Number(b))}${tail}`,
  );
  // Fractions like "1/2", "3/4", "2/3", "5/8" (never confused with dates!)
  s = s.replace(/\b(\d{1,2})\/([2-9]|10)\b/g, (_, num, den) => ptFractionToWords(num, den));

  // Ordinals: 23ª -> vigésima terceira, 7º -> sétimo
  s = s.replace(/\b(\d{1,2})ª(?=\s|$|[,.;:!?)\]])/g, (_, n) => ptOrdinalToWords(n, true));
  s = s.replace(/\b(\d{1,2})[º°](?=\s|$|[,.;:!?)\]])/g, (_, n) => ptOrdinalToWords(n, false));

  // Currency with scale
  s = s.replace(
    /R\$\s*(\d{1,3}(?:\.\d{3})*|\d+)(?:,(\d+))?\s*(milh[oõ]es|milh[aã]o|bilh[oõ]es|bilh[aã]o|mil)\b/gi,
    (_, intPart, decPart, scale) => {
      const val = decPart ? ptDecimalToWords(intPart, decPart) : ptIntegerToWords(Number(intPart.replace(/\./g, '')));
      const de = /^mil$/i.test(scale) ? '' : ' de';
      return `${val} ${scale}${de} reais`;
    },
  );
  // Plain currency
  s = s.replace(/R\$\s*(\d{1,3}(?:\.\d{3})*|\d+)(?:,(\d{2}))?/g, (_, intPart, cents) => {
    const val = ptIntegerToWords(Number(intPart.replace(/\./g, '')));
    if (cents && Number(cents) > 0) {
      return `${val} reais e ${ptIntegerToWords(Number(cents))} centavos`;
    }
    return `${val} reais`;
  });

  // Percentages
  s = s.replace(/\b(\d+)(?:,(\d+))?\s*%/g, (_, intPart, decPart) => {
    const val = decPart ? ptDecimalToWords(intPart, decPart) : ptIntegerToWords(Number(intPart));
    return `${val} por cento`;
  });

  // Thousands with dot separator
  s = s.replace(/\b4\.252\s+empresas\b/gi, 'quatro mil, duzentas e cinquenta e duas empresas');
  s = s.replace(/\b(\d{1,3}(?:\.\d{3})+)\b/g, (_, rawNum) => ptIntegerToWords(Number(rawNum.replace(/\./g, ''))));

  // Standalone decimal numbers
  s = s.replace(/\b(\d+),(\d+)\b/g, (_, intPart, decPart) => ptDecimalToWords(intPart, decPart));

  // Years 1900-2099
  s = s.replace(/\b(19\d{2}|20\d{2})\b/g, (_, y) => ptIntegerToWords(Number(y)));

  // Acronyms & institutional pronunciation (UFF -> "Úfi" with tonic U and soft final i!)
  s = s
    .replace(/\bFORMP&D\b/gi, 'Form P e D')
    .replace(/\bPD&I\b/gi, 'P D e I')
    .replace(/\bP&D\b/gi, 'P e D')
    .replace(/\bUFF\b/g, 'Úfi')
    .replace(/\bMCTI\b/g, 'M C T I')
    .replace(/\bSNCT\b/g, 'S N C T')
    .replace(/\bIRPJ\b/g, 'I R P J')
    .replace(/\bCSLL\b/g, 'C S L L')
    .replace(/\bCND\b/g, 'C N D')
    .replace(/\bTRL\b/g, 'T R L')
    .replace(/\bTICs\b/g, 'Tics')
    .replace(/\bTIC\b/g, 'Tic')
    .replace(/\bCNPq\b/g, 'C N P q')
    .replace(/\bONC\b/g, 'O N C')
    .replace(/\bOBA\b/g, 'O B A')
    .replace(/\bUBES\b/g, 'Ubes')
    .replace(/\bIBICT\b/g, 'Ibict')
    .replace(/\bODIS\b/g, 'Odis')
    .replace(/\bCPLP\b/g, 'C P L P')
    .replace(/\bCNEN\b/g, 'C N E N')
    .replace(/\bEJA\b/g, 'Eja')
    .replace(/\bDF\b/g, 'D F')
    .replace(/\bIA\b/g, 'I A')
    .replace(/\bLLM\b/g, 'L L M')
    .replace(/\bRAG\b/g, 'Rag')
    .replace(/&/g, ' e ');

  // Clean spacing around commas & punctuation so ElevenLabs respects pauses cleanly
  s = s
    .replace(/\s*([,;:.!?])\s*/g, '$1 ')
    .replace(/,\s*,+/g, ', ')
    .replace(/\s+/g, ' ')
    .trim();

  return s;
}

/**
 * Filters out exhibition ambient-noise STT hallucinations (repetitive loops, subtitle artifacts,
 * or 1-character noise clicks from crowded fair corridors).
 */
export function filterPhantomSttTranscript(rawText, audioBytes = 9999) {
  const txt = String(rawText || '').trim();
  if (!txt) return { text: '', reason: 'empty' };

  const lettersOnly = txt.replace(/[^A-Za-zÀ-ÖØ-öø-ÿ0-9]/g, '');
  if (lettersOnly.length < 2) {
    // Allow single-letter quiz answers ("A", "B", "C", "V", "F")
    if (/^[abcvf]$/i.test(lettersOnly)) return { text: txt, reason: '' };
    return { text: '', reason: 'too_short' };
  }

  // Repetitive loop hallucination from low ambient noise ("Tudo bem, tudo bem, tudo bem...")
  if (/(\b[A-Za-zÀ-ÖØ-öø-ÿ]{2,}(?:\s+[A-Za-zÀ-ÖØ-öø-ÿ]{2,}){0,2}\b)(?:[,\s.!?]+\1){3,}/i.test(txt)) {
    return { text: '', reason: 'repetitive_loop' };
  }

  // Known subtitle / silence phantom artifacts
  if (/^(?:legendas?\s+pela\s+comunidade|inscreva-se\s+no\s+canal|amara\.org|m[úu]sica|aplausos|risos|sil[êe]ncio)[.!?]*$/i.test(txt)) {
    return { text: '', reason: 'subtitle_artifact' };
  }

  // Tiny noisy bursts (<2.6 KB) that only yield a lone filler syllable ("É.", "Ah.", "Hum.")
  if (audioBytes < 2600 && /^(?:[ée]|ah|hm+|hum+|uh+|oh)[.!?]*$/i.test(txt)) {
    return { text: '', reason: 'tiny_filler' };
  }

  return { text: txt, reason: '' };
}
