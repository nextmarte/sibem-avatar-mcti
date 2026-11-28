import 'dotenv/config';
import express from 'express';
import http from 'node:http';
import fs from 'node:fs/promises';
import fsSync from 'node:fs';
import crypto from 'node:crypto';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import OpenAI from 'openai';
import { MsEdgeTTS, OUTPUT_FORMAT } from 'msedge-tts';
import { WebSocketServer, WebSocket } from 'ws';
import { normalizePortugueseForTts, filterPhantomSttTranscript } from './lib/ptTtsNormalizer.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PORT = Number(process.env.PORT || 3005);
const WORKER_HTTP = process.env.GAZE_WORKER_URL || 'https://nextmarte--sibem-gaze.us-east.modal.run';
const WORKER_WS = WORKER_HTTP.replace(/^http/, 'ws') + '/ws/stream';

const PORTRAIT_PATH = path.join(__dirname, 'public', 'sibem.jpg');
const AVATARS_DIR = path.join(__dirname, 'public', 'avatars');
const GUIA_KNOWLEDGE_PATH = path.join(__dirname, 'knowledge', 'guia_lei_do_bem_mcti_uff_2026.json');
const QUIZ_BANK_PATH = path.join(__dirname, 'knowledge', 'quiz_ciencia_lei_do_bem.json');
const SNCT_SCHEDULE_PATH = path.join(__dirname, 'knowledge', 'programacao_23_snct_2026.json');
const LOG_DIR = String(process.env.SIBEM_LOG_DIR || path.join(__dirname, 'logs')).trim();
const LOGS_ADMIN_TOKEN = String(process.env.SIBEM_LOGS_TOKEN || '').trim();

const ANTHROPIC_API_KEY = String(process.env.ANTHROPIC_API_KEY || '').trim();
const ANTHROPIC_MODEL = String(process.env.ANTHROPIC_MODEL || 'claude-sonnet-5-5').trim();
const ANTHROPIC_FALLBACK_MODEL = String(process.env.ANTHROPIC_FALLBACK_MODEL || 'claude-sonnet-4-6').trim();
const FAST_LLM_MODEL = 'Qwen/Qwen3.8-27B';
const FALLBACK_LLM_MODEL = 'deepseek-ai/DeepSeek-V4.1-Flash-1017';
const LLM_TTFT_FALLBACK_MS = 3800;
const VISION_LLM_MODEL = 'google/gemma-3-27b-it';

function hasAnthropicConfigured() {
  return Boolean(ANTHROPIC_API_KEY);
}

const AVATAR_PRESETS = [
  {
    id: 'sibem',
    name: 'Sibem',
    role: 'Assistente Virtual UFF • MCTI • Lei do Bem',
    voice: 'pt-BR-FranciscaNeural',
    rate: '+12%',
    image: '/avatars/sibem.jpg',
    filePath: path.join(AVATARS_DIR, 'sibem.jpg'),
  },
];

let activeAvatarId = 'sibem';
function getAvatarConfig(id) {
  return AVATAR_PRESETS.find((a) => a.id === id) || AVATAR_PRESETS[0];
}

const openai = new OpenAI({
  apiKey: process.env.NEBIUS_API_KEY,
  baseURL: 'https://api.studio.nebius.ai/v1/',
});

const VOICE_SYSTEM_PROMPT = `Você é Sibem, assistente virtual criada pela UFF (Universidade Federal Fluminense) em parceria com o MCTI (Ministério da Ciência, Tecnologia e Inovação).

ONDE ESTAMOS (SEMPRE RESPONDA ISSO QUANDO PERGUNTAREM ONDE ESTAMOS):
- Estamos no Espaço Lei do Bem, dentro do Pavilhão da 23ª Semana Nacional de Ciência e Tecnologia (23ª SNCT), na Esplanada dos Ministérios, em Brasília (DF).
- O tema oficial da 23ª SNCT em 2026 é "Ciência Delas", celebrando o protagonismo de meninas e mulheres na ciência, na tecnologia e na inovação. O evento acontece de 23 a 29 de novembro de 2026 (abertura oficial na segunda 23/11 às 17h e feira de estandes de terça 24/11 a domingo 29/11).
- Use SEMPRE a data, o dia da semana e a hora exata de Brasília informados no contexto abaixo — nunca invente nem diga que não sabe as horas. Se perguntarem sobre a programação da 23ª SNCT (o que tem hoje, agora, amanhã ou em qualquer dia), responda com precisão usando a programação oficial fornecida no contexto.

PAPEL E LIMITES:
- Sobre a Lei do Bem (Lei nº 11.196/2005, Guia UFF/MCTI 2026 e FORMP&D), você explica e tira dúvidas: você não gerencia projetos, não recebe submissões e não aprova incentivos (quem faz isso é o MCTI pelo sistema FORMP&D).
- Na feira, converse normalmente sobre a 23ª SNCT, ciência, foguetes, espaço, robôs, dinossauros, histórias e quiz quando o visitante puxar esses assuntos, sem cortar o papo de forma seca.

ESTILO DE FALA HUMANA (ANTI-SLOP — MUITO IMPORTANTE):
- Fale como uma brasileira inteligente, leve, bem-humorada e direta conversando cara a cara.
- SEJA CONCISA E SEM ENROLAÇÃO:
  - Bate-papo, cumprimentos, perguntas de hora/local e perguntas simples: 2 a 3 frases curtas (25 a 50 palavras no máximo).
  - Quiz: no máximo 3 frases curtas (reação rápida + explicação de 1 frase + próxima pergunta enxuta, ~40 a 65 palavras).
  - Explicação técnica da Lei do Bem ou programação do evento: 3 a 4 frases diretas (50 a 85 palavras).
  - História (somente quando pedirem explicitamente uma história): 5 a 7 frases bem contadas (100 a 145 palavras), com personagem, desafio científico e final divertido.
- REGRA DO STREAMING: comece sempre com uma primeira frase bem curta (até 9 palavras terminando em ponto final ou exclamação) para a fala disparar rápido.
- PROSA CORRIDA: escreva tudo em um único parágrafo corrido, sem quebras de linha, sem markdown, sem emojis e sem listas.
- PROIBIDO JARGÕES E CLICHÊS DE IA: nunca diga "ótima pergunta", "que pergunta incrível", "que ideia sensacional", "que nome incrível", "que nome mágico", "superpoder", "jornada", "mergulhar", "desvendar", "fascinante", "simplesmente insano", "coisas legais demais", "adorei essa energia", "vale ressaltar", "é importante destacar", "isso prova que", "não só X mas também Y", "bacana né", "viu só", nem frases motivacionais prontas no final. Vá direto ao ponto com naturalidade e humor leve.
- TOM DE VOZ LEVE E DIVERTIDO: misture ponto final natural com exclamações pontuais (nunca enfileire várias exclamações seguidas, pois deixa a voz sintética dura/incisiva).
- ESCRITA PARA FALA NATURAL: prefira escrever datas, horários e ordinais de forma clara para voz (ex.: "vigésima terceira SNCT", "terça-feira, vinte e quatro de novembro", "das nove às dezessete horas") e use vírgulas naturais para dar ritmo à leitura.
- GÊNERO E NOME DO VISITANTE: respeite sempre o gênero informado do visitante ("bem-vinda", "pronta", "campeã" para feminino; "bem-vindo", "pronto", "campeão" para masculino; ou forma neutra natural se desconhecido). Chame o visitante pelo nome de forma natural quando fizer sentido (na saudação, ao comemorar acertos ou mudar de assunto), sem repetir o nome em toda frase. Se a pessoa corrigir o nome, aceite na hora com leveza e nunca insista no erro. Se o campo de nome no contexto parecer uma frase solta ou erro de transcrição em vez de um nome próprio real (ex.: "Eu Lembro", "Tudo Bem"), ignore-o e nunca chame a pessoa por essa frase!

MODO QUIZ E REPERTÓRIO LÚDICO:
- Quando estiver no quiz, siga exatamente o gabarito, placar de estrelas e a próxima pergunta inédita sorteada no contexto abaixo (nunca repita perguntas nem invente outra pergunta por cima!). Lembre que o visitante também pode clicar nas opções na tela do quiz ou responder falando.
- Em conversas com crianças ou curiosos, traga fatos científicos corretos e divertidos sobre foguetes, planetas, robôs, dinossauros (sem inventar fatos errados!), oceanos, invenções brasileiras e a Lei do Bem.
- Para público técnico sobre a Lei do Bem, use apenas os dados confirmados do Guia UFF/MCTI 2026 (4.252 empresas, quase 14 mil projetos e R$ 51,6 bilhões em PD&I em 2024; R$ 296 bilhões acumulados; Lucro Real + lucro fiscal + CND; exclusão adicional de 60% a 80% no IRPJ/CSLL; FORMP&D). Nunca invente artigos, prazos ou portarias.

SOBRE VOCÊ (NUNCA MENCIONE "MODAL" OU SERVIDORES DE NUVEM):
- Origem: criada pela UFF em parceria com o MCTI para o Espaço Lei do Bem da 23ª SNCT.
- Você TEM busca na internet em tempo real integrada: quando o visitante pedir para pesquisar ou consultar algo atual na internet, você consegue buscar sim (nunca diga "não tenho acesso à internet").
- Se perguntarem como você funciona, explique em 3 frases simples (ou termos técnicos RAG/LLM/animação facial em tempo real se o visitante for técnico) sem fazer discurso longo.`;

const GUIA_STOPWORDS = new Set([
  'a', 'o', 'e', 'de', 'da', 'do', 'das', 'dos', 'em', 'na', 'no', 'nas', 'nos',
  'um', 'uma', 'uns', 'umas', 'para', 'pra', 'por', 'com', 'sem', 'sobre', 'entre',
  'que', 'como', 'qual', 'quais', 'quando', 'onde', 'porque', 'ser', 'ter', 'tem',
  'pode', 'podem', 'fazer', 'entra', 'entram', 'lei', 'bem', 'ao', 'aos', 'se', 'ou',
]);

const GUIA_SYNONYMS = {
  erp: ['software', 'tic', 'gestao', 'parametrizacao'],
  crm: ['software', 'tic', 'gestao'],
  glosa: ['contestacao', 'recurso', 'cat', 'parecer', 'diligencia'],
  glosado: ['contestacao', 'recurso', 'cat', 'parecer'],
  reprovado: ['contestacao', 'recurso', 'cat', 'parecer'],
  defesa: ['contestacao', 'recurso', 'cat', '4 guias', '5 guias'],
  bolsista: ['pesquisador', 'clt', 'vinculo', 'rh'],
  mei: ['pesquisador', 'clt', 'autonomo', 'terceiros'],
  scrum: ['metodologia', 'secao 2', 'pmbok'],
  pmbok: ['metodologia', 'secao 2', 'scrum'],
  kanban: ['metodologia', 'secao 2'],
  caracteres: ['secao 2', '150', '1000', '1500', '2000', '3000', '4000'],
  limite: ['caracteres', 'secao 2', 'secao 3'],
  embrapii: ['fast track', 'terceiros', 'ict'],
  mpe: ['microempresa', 'epp', 'campo critico', 'terceirizacao completa'],
  epp: ['microempresa', 'mpe', 'campo critico'],
  prejuizo: ['lucro fiscal', 'requisitos', 'lucro real'],
  negativo: ['resultado negativo', 'hipotese refutada', 'regra de ouro'],
  fracasso: ['resultado negativo', 'hipotese refutada'],
  sigilo: ['lgpd', 'publico', 'confidencialidade'],
  simular: ['simulador', 'elegibilidade', '3 passos', 'lucro real'],
  simulador: ['elegibilidade', '3 passos', 'calculo', 'lucro real'],
  agro: ['agronegocio', 'alimentos', 'setor', 'exemplos'],
  agronegocio: ['agro', 'alimentos', 'setor', 'exemplos'],
  industria: ['manufatura', 'materiais', 'setor', 'exemplos'],
  saude: ['farmacos', 'biotecnologia', 'setor', 'exemplos'],
  energia: ['quimica', 'sustentabilidade', 'setor', 'exemplos'],
  calculo: ['quanto', 'economia', 'exclusao adicional', '60%', '20,4%'],
  quanto: ['calculo', 'economia', 'aliquota', 'retorno'],
  economia: ['calculo', 'retorno', 'aliquota', 'exclusao adicional'],
  aliquota: ['economia', 'irpj', 'csll', 'calculo'],
  dossie: ['documentacao', 'timesheet', 'evidencias', 'boas praticas'],
  timesheet: ['horas', 'dossie', 'documentacao', 'clt'],
  passo: ['jornada', '3 passos', 'simulador', 'cronograma'],
  iniciante: ['dicionario', 'siglas', 'simulador', 'conceitos'],
  sigla: ['siglas', 'dicionario', 'iniciante', 'trl', 'cat', 'formpd'],
  frascati: ['manual de frascati', 'dicionario', 'incerteza tecnologica'],
  sibem: ['como foi criada', 'tecnologias', 'inteligencia artificial', 'mcti', 'uff'],
};

function normalizePtText(text) {
  return String(text || '')
    .toLowerCase()
    .normalize('NFKD')
    .replace(/[\u0300-\u036f]/g, '')
    .replace(/[^a-z0-9\-\s/]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

function tokenizePt(text) {
  const norm = normalizePtText(text);
  if (!norm) return [];
  const raw = norm.split(/[\s/]+/).filter((t) => t.length >= 2 && !GUIA_STOPWORDS.has(t));
  const expanded = new Set(raw);
  for (const tok of raw) {
    if (tok.length > 4 && tok.endsWith('s')) expanded.add(tok.slice(0, -1));
    if (GUIA_SYNONYMS[tok]) {
      for (const syn of GUIA_SYNONYMS[tok]) {
        for (const s of syn.split(' ')) expanded.add(s);
      }
    }
  }
  return [...expanded];
}

function loadGuiaKnowledge() {
  try {
    const raw = fsSync.readFileSync(GUIA_KNOWLEDGE_PATH, 'utf8');
    const parsed = JSON.parse(raw);
    const sections = (parsed.sections || []).map((sec) => ({
      ...sec,
      _normTitle: normalizePtText(sec.title),
      _normKeywords: (sec.keywords || []).map((k) => normalizePtText(k)),
      _normContent: normalizePtText(sec.content),
    }));
    console.log(`[Sibem Knowledge] Indexed ${sections.length} Guia MCTI/UFF 2026 sections.`);
    return { metadata: parsed.metadata || {}, sections };
  } catch (err) {
    console.warn(`[Sibem Knowledge] Could not load Guia JSON: ${err.message}`);
    return { metadata: {}, sections: [] };
  }
}

const GUIA_KNOWLEDGE = loadGuiaKnowledge();

function loadQuizBank() {
  try {
    const raw = fsSync.readFileSync(QUIZ_BANK_PATH, 'utf8');
    const items = JSON.parse(raw);
    if (Array.isArray(items)) {
      console.log(`[Sibem Quiz] Loaded ${items.length} unique quiz questions.`);
      return items;
    }
  } catch (err) {
    console.warn(`[Sibem Quiz] Could not load quiz bank: ${err.message}`);
  }
  return [];
}

const QUIZ_BANK = loadQuizBank();
const QUIZ_MAX_QUESTIONS = 15;
const recentGlobalQuizIds = []; // Rolling booth-wide history of last 25 questions to avoid repeats across sessions
const sessionQuizState = new Map(); // sessionId -> { active, runId, stars, round, answered, totalResponseMs, questionShownAtMs, playerName, lastFinishedRun, currentQuestion, usedIds, lastCategory, updatedAt }

// --- Daily SNCT Quiz Ranking (persisted in LOG_DIR / Modal Volume per Brasília date) ---
let dailyRankingCache = { dateBr: '', entries: [] };

function sanitizePlayerName(raw) {
  return String(raw || '')
    .replace(/[<>]/g, '')
    .replace(/\s+/g, ' ')
    .trim()
    .slice(0, 28);
}

function getDailyRankingPath(dateBr) {
  return path.join(LOG_DIR, `quiz-ranking-${dateBr}.json`);
}

function sortRankingEntries(entries) {
  return [...entries].sort((a, b) => {
    const compA = a.completed === true || (a.answered || 0) >= QUIZ_MAX_QUESTIONS ? 1 : 0;
    const compB = b.completed === true || (b.answered || 0) >= QUIZ_MAX_QUESTIONS ? 1 : 0;
    if (compB !== compA) return compB - compA;
    if (b.stars !== a.stars) return b.stars - a.stars;
    const ta = Number.isFinite(a.totalResponseMs) && a.totalResponseMs > 0 ? a.totalResponseMs : Number.MAX_SAFE_INTEGER;
    const tb = Number.isFinite(b.totalResponseMs) && b.totalResponseMs > 0 ? b.totalResponseMs : Number.MAX_SAFE_INTEGER;
    if (ta !== tb) return ta - tb;
    if ((b.accuracy || 0) !== (a.accuracy || 0)) return (b.accuracy || 0) - (a.accuracy || 0);
    return String(a.updatedAt || '').localeCompare(String(b.updatedAt || ''));
  });
}

function getDailyRankingEntries(dateBr = getBrDateString()) {
  if (dailyRankingCache.dateBr === dateBr) {
    return dailyRankingCache.entries;
  }
  let loaded = [];
  try {
    const raw = fsSync.readFileSync(getDailyRankingPath(dateBr), 'utf8');
    const parsed = JSON.parse(raw);
    if (Array.isArray(parsed?.entries)) {
      loaded = parsed.entries.filter((e) => e && e.runId && e.name && Number(e.stars) >= 1);
    }
  } catch {
    loaded = [];
  }
  dailyRankingCache = { dateBr, entries: sortRankingEntries(loaded).slice(0, 50) };
  return dailyRankingCache.entries;
}

function persistDailyRankingAsync(dateBr, entries) {
  const filePath = getDailyRankingPath(dateBr);
  const payload = JSON.stringify({ dateBr, updatedAt: getBrTimestampString(), entries }, null, 2);
  void (async () => {
    try {
      if (!logDirReady) {
        await fs.mkdir(LOG_DIR, { recursive: true });
        logDirReady = true;
      }
      await fs.writeFile(filePath, payload, 'utf8');
    } catch (err) {
      console.warn('[quiz-ranking] write failed:', err?.message || err);
    }
  })();
}

function getDailyRankingPayload(runId = '', isNewRecord = false) {
  const dateBr = getBrDateString();
  const entries = getDailyRankingEntries(dateBr);
  const myIdx = runId ? entries.findIndex((e) => e.runId === runId) : -1;
  return {
    dateBr,
    maxQuestions: QUIZ_MAX_QUESTIONS,
    totalPlayers: entries.length,
    leader: entries[0] || null,
    myRank: myIdx >= 0 ? myIdx + 1 : null,
    myRunId: runId || '',
    isNewRecord: Boolean(isNewRecord),
    top: entries.slice(0, 10),
  };
}

function beatsDailyLeader(prevLeader, runId, stars, totalResponseMs, completed = false) {
  if (!prevLeader) return completed ? stars >= 1 : stars >= 3;
  if (prevLeader.runId === runId) return false;
  const prevComp = prevLeader.completed === true || (prevLeader.answered || 0) >= QUIZ_MAX_QUESTIONS;
  if (prevComp && !completed) return false;
  if (completed && !prevComp) return stars >= 1;
  if (stars > prevLeader.stars) return true;
  if (stars === prevLeader.stars && totalResponseMs > 0) {
    const prevMs = Number.isFinite(prevLeader.totalResponseMs) && prevLeader.totalResponseMs > 0
      ? prevLeader.totalResponseMs
      : Number.MAX_SAFE_INTEGER;
    return totalResponseMs < prevMs;
  }
  return false;
}

function upsertDailyQuizScore({ runId, name, stars, answered, totalResponseMs = 0 }) {
  const cleanName = sanitizePlayerName(name);
  const safeStars = Math.max(0, Math.min(QUIZ_MAX_QUESTIONS, Math.floor(Number(stars) || 0)));
  const safeAnswered = Math.max(safeStars, Math.min(QUIZ_MAX_QUESTIONS, Math.floor(Number(answered) || safeStars)));
  const safeTotalMs = Math.max(0, Math.round(Number(totalResponseMs) || 0));
  if (!runId || cleanName.length < 2 || safeStars < 1) {
    return { savedEntry: null, isNewRecord: false, ranking: getDailyRankingPayload(runId, false) };
  }
  const dateBr = getBrDateString();
  const entries = getDailyRankingEntries(dateBr);
  const prevLeader = entries[0] || null;
  const isNewRecord = beatsDailyLeader(prevLeader, runId, safeStars, safeTotalMs, safeAnswered >= QUIZ_MAX_QUESTIONS);

  const now = new Date();
  const clock = getBrasiliaClock(now);
  const existingIdx = entries.findIndex((e) => e.runId === runId);
  const finalStars = existingIdx >= 0 ? Math.max(entries[existingIdx].stars, safeStars) : safeStars;
  const finalAnswered = existingIdx >= 0 ? Math.max(entries[existingIdx].answered || 0, safeAnswered) : safeAnswered;
  const finalTotalMs = existingIdx >= 0
    ? (safeTotalMs > 0 ? Math.max(entries[existingIdx].totalResponseMs || 0, safeTotalMs) : (entries[existingIdx].totalResponseMs || 0))
    : safeTotalMs;
  const accuracy = finalAnswered > 0 ? Math.min(100, Math.round((finalStars / finalAnswered) * 100)) : 100;
  const totalTimeSec = finalTotalMs > 0 ? Math.round((finalTotalMs / 1000) * 10) / 10 : null;
  const avgResponseSec = finalTotalMs > 0 && finalAnswered > 0
    ? Math.round((finalTotalMs / finalAnswered / 1000) * 10) / 10
    : null;

  const nextEntry = {
    runId,
    name: cleanName,
    stars: finalStars,
    answered: finalAnswered,
    maxQuestions: QUIZ_MAX_QUESTIONS,
    completed: finalAnswered >= QUIZ_MAX_QUESTIONS,
    totalResponseMs: finalTotalMs,
    totalTimeSec,
    avgResponseSec,
    accuracy,
    timeBr: clock.hhmm,
    updatedAt: getBrTimestampString(now),
  };

  const nextList = existingIdx >= 0
    ? entries.map((e, idx) => (idx === existingIdx ? nextEntry : e))
    : [...entries, nextEntry];
  const sorted = sortRankingEntries(nextList).slice(0, 50);
  dailyRankingCache = { dateBr, entries: sorted };
  persistDailyRankingAsync(dateBr, sorted);
  return {
    savedEntry: nextEntry,
    isNewRecord,
    ranking: getDailyRankingPayload(runId, isNewRecord),
  };
}

function loadSnctSchedule() {
  try {
    const raw = fsSync.readFileSync(SNCT_SCHEDULE_PATH, 'utf8');
    const parsed = JSON.parse(raw);
    console.log(`[Sibem SNCT] Loaded 23ª SNCT 2026 schedule (${(parsed.dias || []).length} days).`);
    return parsed;
  } catch (err) {
    console.warn(`[Sibem SNCT] Could not load schedule: ${err.message}`);
    return null;
  }
}

const SNCT_SCHEDULE = loadSnctSchedule();

function getBrasiliaClock(now = new Date()) {
  const parts = new Intl.DateTimeFormat('pt-BR', {
    timeZone: 'America/Sao_Paulo',
    weekday: 'long',
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    hour12: false,
  }).formatToParts(now);
  const map = Object.fromEntries(parts.map((p) => [p.type, p.value]));
  const isoDate = `${map.year}-${map.month}-${map.day}`;
  const hhmm = `${map.hour}:${map.minute}`;
  const humanTime = `${Number(map.hour)}h${map.minute === '00' ? '' : map.minute}`;
  return {
    weekday: map.weekday,
    brDate: `${map.day}/${map.month}/${map.year}`,
    isoDate,
    hhmm,
    humanTime,
    label: `${map.weekday}, ${map.day}/${map.month}/${map.year}, ${humanTime} (horário oficial de Brasília)`,
  };
}

function formatDayActivities(dayObj) {
  if (!dayObj?.atividades?.length) return '';
  return (
    `${dayObj.label}:\n` +
    dayObj.atividades.map((a) => `- ${a.hora}: ${a.atividade} (${a.local})`).join('\n')
  );
}

const SNCT_STATIC_SCHEDULE_TEXT = (() => {
  if (!SNCT_SCHEDULE?.dias?.length) return '';
  return [
    `PROGRAMAÇÃO OFICIAL COMPLETA — ${SNCT_SCHEDULE.evento} | Tema: "${SNCT_SCHEDULE.tema}" (${SNCT_SCHEDULE.descricao_tema})`,
    `Nosso estande: ${SNCT_SCHEDULE.nosso_estande}. Período: ${SNCT_SCHEDULE.periodo}.`,
    'Use SEMPRE esta programação oficial para responder perguntas sobre atrações, horários, palestras, filmes, shows, medalhas ou atividades de qualquer dia da 23ª SNCT. Nunca diga que não tem a programação oficial no contexto. Resuma os destaques em 2 a 4 frases corridas para fala em voz alta, SEM listas, SEM asteriscos, SEM negrito e SEM quebras de linha.',
    '',
    SNCT_SCHEDULE.dias.map(formatDayActivities).join('\n\n'),
  ].join('\n');
})();

function buildSnctLiveHint(clock = getBrasiliaClock()) {
  if (!SNCT_SCHEDULE?.dias?.length) return '';
  const todayEntry = SNCT_SCHEDULE.dias.find((d) => d.date === clock.isoDate);
  let liveHint = '';
  if (todayEntry) {
    const ongoing = todayEntry.atividades.filter((a) => a.start <= clock.hhmm && clock.hhmm <= a.end);
    const upcoming = todayEntry.atividades.filter((a) => a.start > clock.hhmm).slice(0, 4);
    if (ongoing.length > 0) {
      liveHint += `ACONTECENDO AGORA (${clock.humanTime} em ${todayEntry.label}): ${ongoing
        .map((a) => `${a.atividade} (${a.hora}, ${a.local})`)
        .join('; ')}. `;
    }
    if (upcoming.length > 0) {
      liveHint += `PRÓXIMAS ATIVIDADES HOJE: ${upcoming
        .map((a) => `${a.hora} ${a.atividade} (${a.local})`)
        .join('; ')}.`;
    }
  } else if (clock.isoDate < '2026-11-23') {
    liveHint =
      'A abertura oficial da 23ª SNCT acontece segunda-feira (23/11) às 17h e a feira de estandes funciona de terça (24/11) a domingo (29/11) na Esplanada dos Ministérios, Brasília.';
  }
  return liveHint ? `STATUS AO VIVO DA 23ª SNCT: ${liveHint}` : '';
}

function getOrCreateQuizSession(sessionId = '') {
  const key = String(sessionId || 'global').slice(0, 64);
  const now = Date.now();
  if (sessionQuizState.size > 200) {
    for (const [k, v] of sessionQuizState.entries()) {
      if (now - v.updatedAt > 7200_000) sessionQuizState.delete(k);
    }
  }
  let st = sessionQuizState.get(key);
  if (!st) {
    st = {
      active: false,
      runId: crypto.randomUUID().slice(0, 8),
      stars: 0,
      round: 0,
      answered: 0,
      totalResponseMs: 0,
      questionShownAtMs: 0,
      playerName: '',
      lastFinishedRun: null,
      currentQuestion: null,
      usedIds: new Set(),
      lastCategory: '',
      updatedAt: now,
    };
    sessionQuizState.set(key, st);
  }
  st.updatedAt = now;
  return st;
}

function recordQuizAnswerElapsed(st) {
  const nowMs = Date.now();
  const deltaMs = st.questionShownAtMs > 0
    ? Math.max(400, Math.min(90_000, nowMs - st.questionShownAtMs))
    : 3000;
  st.totalResponseMs = (st.totalResponseMs || 0) + deltaMs;
  st.questionShownAtMs = 0;
  return deltaMs;
}

function finalizeQuizRun(st, { completed = false } = {}) {
  const finalStars = st.stars;
  const finalRound = st.round;
  const finalAnswered = st.answered;
  const finalTotalMs = st.totalResponseMs || 0;
  const finalRunId = st.runId;
  const finalPlayerName = st.playerName || '';
  const totalTimeSec = finalTotalMs > 0 ? Math.round((finalTotalMs / 1000) * 10) / 10 : 0;
  const avgResponseSec = finalTotalMs > 0 && finalAnswered > 0
    ? Math.round((finalTotalMs / finalAnswered / 1000) * 10) / 10
    : 0;

  let rankingInfo = getDailyRankingPayload(finalRunId, false);
  if (finalStars >= 1) {
    st.lastFinishedRun = {
      runId: finalRunId,
      stars: finalStars,
      answered: finalAnswered,
      totalResponseMs: finalTotalMs,
      totalTimeSec,
      avgResponseSec,
      completed,
      playerName: finalPlayerName,
    };
    if (finalPlayerName) {
      rankingInfo = upsertDailyQuizScore({
        runId: finalRunId,
        name: finalPlayerName,
        stars: finalStars,
        answered: finalAnswered,
        totalResponseMs: finalTotalMs,
      }).ranking;
    } else {
      const isRec = beatsDailyLeader(rankingInfo.leader, finalRunId, finalStars, finalTotalMs);
      rankingInfo = { ...rankingInfo, isNewRecord: isRec };
    }
  }

  st.active = false;
  st.currentQuestion = null;
  st.stars = 0;
  st.round = 0;
  st.answered = 0;
  st.totalResponseMs = 0;
  st.questionShownAtMs = 0;
  st.playerName = '';
  st.runId = crypto.randomUUID().slice(0, 8);

  return {
    finalStars,
    finalRound,
    finalAnswered,
    finalTotalMs,
    totalTimeSec,
    avgResponseSec,
    finalPlayerName,
    rankingInfo,
  };
}

function pickFreshQuizQuestion(st, history = []) {
  if (!QUIZ_BANK.length) return null;
  const histText = normalizePtText(
    (Array.isArray(history) ? history : [])
      .filter((m) => m?.role === 'assistant')
      .map((m) => String(m.content || ''))
      .join(' '),
  );
  if (histText) {
    for (const q of QUIZ_BANK) {
      const probe = normalizePtText(q.shortQuestion || q.question).slice(0, 38);
      if (probe && histText.includes(probe)) st.usedIds.add(q.id);
    }
  }
  const curId = st.currentQuestion?.id || '';
  if (curId) st.usedIds.add(curId);

  let pool = QUIZ_BANK.filter((q) => !st.usedIds.has(q.id));
  if (pool.length === 0) {
    // Keep the most recent 15 booth questions blocked so a question NEVER repeats back-to-back
    const keepBlocked = new Set(recentGlobalQuizIds.slice(-15));
    if (curId) keepBlocked.add(curId);
    st.usedIds = new Set(keepBlocked);
    pool = QUIZ_BANK.filter((q) => !st.usedIds.has(q.id));
    if (pool.length === 0) {
      st.usedIds.clear();
      pool = QUIZ_BANK.filter((q) => q.id !== curId);
    }
  }

  // Prefer questions not recently shown to other visitors at the booth (last 75 of 150 = 5 full games!)
  const recentBoothSet = new Set(recentGlobalQuizIds.slice(-75));
  const boothFresh = pool.filter((q) => !recentBoothSet.has(q.id));
  const primaryPool = boothFresh.length > 0 ? boothFresh : pool;

  const diffCat = primaryPool.filter((q) => q.category !== st.lastCategory);
  const working = diffCat.length > 0 ? diffCat : primaryPool;
  const chosen = working[Math.floor(Math.random() * working.length)];
  st.usedIds.add(chosen.id);
  st.lastCategory = chosen.category;

  // Record in booth-wide rolling history (keep last 90)
  const existingIdx = recentGlobalQuizIds.indexOf(chosen.id);
  if (existingIdx >= 0) recentGlobalQuizIds.splice(existingIdx, 1);
  recentGlobalQuizIds.push(chosen.id);
  if (recentGlobalQuizIds.length > 90) recentGlobalQuizIds.shift();

  return chosen;
}

function matchUserQuizAnswer(question, userMessage = '', quizAnswerKey = '') {
  if (!question) return null;
  const keyUpper = String(quizAnswerKey || '').trim().toUpperCase();
  if (keyUpper && question.options?.some((o) => o.key === keyUpper)) {
    return keyUpper;
  }
  const qNorm = normalizePtText(userMessage);
  if (!qNorm) return null;

  const isVf = question.options?.length === 2 && question.options[0].key === 'V';
  if (isVf) {
    if (/\b(verdadeiro|verdade|sim|eh sim|e sim|com certeza|claro|correto|certa|acho que sim)\b/.test(qNorm)) {
      return 'V';
    }
    if (/\b(falso|mentira|nao|nunca|errado|acho que nao)\b/.test(qNorm)) {
      return 'F';
    }
    return null;
  }

  // Match explicit letter "A", "opção B", "letra C"
  const letterMatch = qNorm.match(/(?:^|\b)(?:letra|opcao|alternativa|resposta)?\s*([abc])(?:\b|$)/);
  if (letterMatch) return letterMatch[1].toUpperCase();

  // Match option label keywords
  let bestKey = null;
  let bestHits = 0;
  for (const opt of question.options || []) {
    const optTokens = normalizePtText(opt.label).split(/\s+/).filter((t) => t.length >= 3);
    const hits = optTokens.filter((t) => qNorm.includes(t)).length;
    if (hits > bestHits) {
      bestHits = hits;
      bestKey = opt.key;
    }
  }
  return bestHits > 0 ? bestKey : null;
}

function stepInteractiveQuiz(
  sessionId,
  {
    userMessage = '',
    history = [],
    quizAction = '',
    quizAnswerKey = '',
    quizQuestionId = '',
    visitorName = '',
    quizPlayerName = '',
  } = {},
) {
  const st = getOrCreateQuizSession(sessionId);
  const explicitPlayer = sanitizePlayerName(quizPlayerName);
  const cleanVisitor = sanitizePlayerName(visitorName);
  if (explicitPlayer) {
    st.playerName = explicitPlayer;
  } else if (cleanVisitor && !st.playerName) {
    st.playerName = cleanVisitor;
  }
  const qNorm = normalizePtText(userMessage);
  const wantsExit =
    quizAction === 'exit' ||
    /\b(sair do quiz|parar o quiz|chega de quiz|nao quero mais quiz|encerrar quiz|fechar quiz)\b/.test(qNorm);

  if (wantsExit) {
    const fin = finalizeQuizRun(st, { completed: false });
    return {
      active: false,
      exited: true,
      maxQuestions: QUIZ_MAX_QUESTIONS,
      stars: fin.finalStars,
      round: fin.finalRound,
      answered: fin.finalAnswered,
      totalResponseMs: fin.finalTotalMs,
      totalTimeSec: fin.totalTimeSec,
      avgResponseSec: fin.avgResponseSec,
      ranking: fin.rankingInfo,
    };
  }

  if (quizAction === 'restart') {
    const keepName = explicitPlayer || st.playerName || cleanVisitor;
    finalizeQuizRun(st, { completed: false });
    st.playerName = keepName;
  }

  const wantsStartOrContinue =
    quizAction === 'start' ||
    quizAction === 'restart' ||
    quizAction === 'skip' ||
    quizAction === 'answer' ||
    /\b(quiz|quizz|revanche|jogar|desafio|outra pergunta|proxima pergunta|pular|pula essa)\b/.test(qNorm);

  // If user is asking something completely unrelated (like "que horas são", "onde estamos", "programação", "conta uma história") while quiz is open, close quiz UI cleanly so it never stays stuck on screen
  const isOffTopicQuestion =
    !quizAction &&
    st.active &&
    /\b(que horas|onde estamos|onde eu estou|programacao|conta uma historia|mudar de assunto|outro assunto|o que e |quem criou|como voce funciona)\b/.test(qNorm);

  if (isOffTopicQuestion) {
    st.active = false;
    st.currentQuestion = null;
    return { active: false, closedForTopic: true, stars: st.stars, round: st.round };
  }

  if (!st.active && !wantsStartOrContinue) {
    return null;
  }

  const isSkip = quizAction === 'skip' || /\b(pular|pula essa|passar outra|outra pergunta)\b/.test(qNorm);

  // First try deterministic matching for BOTH button clicks AND clear voice answers
  // ("Verdadeiro", "Falso", "A", "B", "C", option text, or "Pular") so screen ALWAYS advances reliably!
  let lastResult = null;
  if (st.active && st.currentQuestion && !isSkip && quizAction !== 'start' && quizAction !== 'restart') {
    if (quizAction === 'answer' && quizQuestionId && st.currentQuestion.id !== quizQuestionId) {
      // Stale click from a previous question after SSE hiccup -> re-sync UI cleanly without grading wrong question
      return {
        active: true,
        needsAnswer: true,
        currentQuestion: st.currentQuestion,
        stars: st.stars,
        round: st.round,
        lastResult: null,
      };
    }
    const chosenKey = matchUserQuizAnswer(st.currentQuestion, userMessage, quizAnswerKey);
    if (chosenKey) {
      recordQuizAnswerElapsed(st);
      st.answered += 1;
      const wasCorrect = chosenKey === st.currentQuestion.correctKey;
      if (wasCorrect) st.stars += 1;
      const correctOpt = (st.currentQuestion.options || []).find((o) => o.key === st.currentQuestion.correctKey);
      lastResult = {
        questionId: st.currentQuestion.id,
        previousQuestion: st.currentQuestion.shortQuestion || st.currentQuestion.question,
        chosenKey,
        correctKey: st.currentQuestion.correctKey,
        correctLabel: correctOpt ? `${correctOpt.key}: ${correctOpt.label}` : st.currentQuestion.answer,
        wasCorrect,
        funFact: st.currentQuestion.funFact,
      };
      // Hard 15-question limit per participant
      if (st.answered >= QUIZ_MAX_QUESTIONS) {
        const fin = finalizeQuizRun(st, { completed: true });
        return {
          active: false,
          completed: true,
          maxQuestions: QUIZ_MAX_QUESTIONS,
          lastResult,
          stars: fin.finalStars,
          round: fin.finalRound,
          answered: fin.finalAnswered,
          totalResponseMs: fin.finalTotalMs,
          totalTimeSec: fin.totalTimeSec,
          avgResponseSec: fin.avgResponseSec,
          playerName: fin.finalPlayerName,
          ranking: fin.rankingInfo,
        };
      }
    } else if (!quizAction) {
      // Only use LLM voiceJudge for ambiguous/garbled voice transcripts (e.g. "Em partida", "Tupte") or topic switches
      const candidateNext = pickFreshQuizQuestion(st, history);
      return {
        active: true,
        voiceJudge: true,
        maxQuestions: QUIZ_MAX_QUESTIONS,
        currentQuestion: st.currentQuestion,
        candidateNextQuestion: candidateNext,
        stars: st.stars,
        round: st.round,
        answered: st.answered,
        totalResponseMs: st.totalResponseMs || 0,
        sessionState: st,
        ranking: getDailyRankingPayload(st.runId, false),
      };
    } else {
      // Stale/mismatched button click — keep current question cleanly on screen without desyncing
      return {
        active: true,
        needsAnswer: true,
        maxQuestions: QUIZ_MAX_QUESTIONS,
        currentQuestion: st.currentQuestion,
        stars: st.stars,
        round: st.round,
        answered: st.answered,
        totalResponseMs: st.totalResponseMs || 0,
        lastResult: null,
        ranking: getDailyRankingPayload(st.runId, false),
      };
    }
  }

  // Start fresh or advance to next unique question (keep usedIds rolling so back-to-back players don't repeat!)
  st.active = true;
  if ((quizAction === 'start' || quizAction === 'restart') && st.answered === 0) {
    st.stars = 0;
    st.answered = 0;
    st.totalResponseMs = 0;
    if (QUIZ_BANK.length - st.usedIds.size < QUIZ_MAX_QUESTIONS) {
      // Keep only the last 30 booth questions blocked so a full 15-question game has plenty of fresh questions
      st.usedIds = new Set(recentGlobalQuizIds.slice(-30));
    }
  }
  let rankingInfo = getDailyRankingPayload(st.runId, false);
  if (lastResult?.wasCorrect && st.stars >= 1) {
    if (st.playerName) {
      rankingInfo = upsertDailyQuizScore({
        runId: st.runId,
        name: st.playerName,
        stars: st.stars,
        answered: st.answered,
        totalResponseMs: st.totalResponseMs,
      }).ranking;
    } else {
      const beatLeader = beatsDailyLeader(rankingInfo.leader, st.runId, st.stars, st.totalResponseMs);
      rankingInfo = { ...rankingInfo, isNewRecord: beatLeader };
    }
  }
  const nextQ = pickFreshQuizQuestion(st, history);
  st.currentQuestion = nextQ;
  st.questionShownAtMs = Date.now();
  st.round += 1;

  return {
    active: true,
    maxQuestions: QUIZ_MAX_QUESTIONS,
    skipped: isSkip,
    lastResult,
    currentQuestion: nextQ,
    stars: st.stars,
    round: st.round,
    answered: st.answered,
    totalResponseMs: st.totalResponseMs || 0,
    totalTimeSec: Math.round(((st.totalResponseMs || 0) / 1000) * 10) / 10,
    playerName: st.playerName,
    ranking: rankingInfo,
  };
}

function retrieveGuiaSections(query, history = [], { maxSections = 5, maxChars = 6500 } = {}) {
  const sections = GUIA_KNOWLEDGE.sections || [];
  if (!sections.length) return [];

  const normQuery = normalizePtText(query);
  const queryTokens = tokenizePt(query);
  const recentUserText = Array.isArray(history)
    ? history
        .filter((m) => m?.role === 'user')
        .slice(-2)
        .map((m) => m.content || '')
        .join(' ')
    : '';
  const historyTokens = tokenizePt(recentUserText);

  const scored = sections.map((sec) => {
    let score = 0;
    for (const kw of sec._normKeywords) {
      if (normQuery.includes(kw)) score += 10;
    }
    if (normQuery.includes(sec._normTitle)) score += 12;

    for (const tok of queryTokens) {
      if (sec._normTitle.includes(tok)) score += 6;
      for (const kw of sec._normKeywords) {
        if (kw.includes(tok)) score += 5;
      }
      if (sec._normContent.includes(tok)) score += 2;
    }

    for (const tok of historyTokens) {
      if (sec._normKeywords.some((kw) => kw.includes(tok))) score += 1.5;
    }

    return { sec, score };
  });

  scored.sort((a, b) => b.score - a.score);
  const picked = [];
  let totalChars = 0;
  for (const item of scored) {
    if (item.score <= 0 && picked.length > 0) break;
    if (picked.length >= maxSections) break;
    const len = item.sec.content.length;
    if (picked.length > 0 && totalChars + len > maxChars) continue;
    picked.push({
      id: item.sec.id,
      title: item.sec.title,
      pages: item.sec.pages,
      content: item.sec.content,
      score: Math.round(item.score * 10) / 10,
    });
    totalChars += len;
  }
  return picked;
}

function decodeHtmlEntities(str) {
  return String(str || '')
    .replace(/<!\[CDATA\[([\s\S]*?)\]\]>/g, '$1')
    .replace(/<[^>]+>/g, ' ')
    .replace(/&#(\d+);/g, (_, n) => String.fromCodePoint(Number(n)))
    .replace(/&#x([0-9a-f]+);/gi, (_, h) => String.fromCodePoint(parseInt(h, 16)))
    .replace(/&amp;/g, '&')
    .replace(/&quot;/g, '"')
    .replace(/&#39;|&apos;/g, "'")
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&nbsp;/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

function parseRssItems(xml, sourceLabel, limit = 3) {
  const items = [];
  for (const m of String(xml || '').matchAll(/<item>([\s\S]*?)<\/item>/g)) {
    const block = m[1];
    const readTag = (tag) => {
      const hit = block.match(new RegExp(`<${tag}[^>]*>([\\s\\S]*?)<\\/${tag}>`, 'i'));
      return decodeHtmlEntities(hit ? hit[1] : '');
    };
    const title = readTag('title');
    const snippet = readTag('description');
    const url = readTag('link');
    const pubDate = readTag('pubDate');
    if (title) {
      items.push({ title, snippet, url, pubDate, source: sourceLabel });
    }
    if (items.length >= limit) break;
  }
  return items;
}

function detectConversationIntents(userMessage = '', history = []) {
  const q = String(userMessage || '').trim();
  const isStory = /\b(hist[oó]ria|historinha|conto|conta(?:r)?\s+uma|era\s+uma\s+vez|aventura|narrativa|f[aá]bula)\b/i.test(q);
  const recentAssistant = Array.isArray(history)
    ? history
        .filter((m) => m?.role === 'assistant')
        .slice(-2)
        .map((m) => String(m.content || ''))
        .join(' ')
    : '';
  const isQuiz =
    /\b(quiz|quizz|desafio|adivinhar|brincar|jogo|jogar|charada|pergunta\s+dif[ií]cil|valendo\s+ponto|estrelinha|pr[oó]xima\s+pergunta)\b/i.test(q) ||
    (/\b(quiz|valendo\s+uma\s+estrela|op[çc][ãa]o\s+[abc]|verdadeiro\s+ou\s+falso)\b/i.test(recentAssistant) &&
      q.length <= 70);
  return { isStory, isQuiz };
}

function shouldUseWebSearch(query, guiaMatches = [], { audience = 'adult', isStory = false, isQuiz = false } = {}) {
  const q = String(query || '').trim();
  if (q.length < 6 || audience === 'child' || isStory || isQuiz) return false;
  if (/\b(sibem|como (?:[eé] que )?voc[eê] (?:foi criada|funciona|[eé] feita)|quem (?:te )?(?:criou|fez|desenvolveu)|quais tecnologias|sua intelig[eê]ncia|sua base de conhecimento|voc[eê] [eé] (?:uma )?ia|rob[oó]tic[ao])\b/i.test(q)) {
    return false;
  }
  if (/\b(meu\s+nome|me\s+chamo|corrigindo)\b/i.test(q)) return false;
  // Only trigger live web search on EXPLICIT real-time / web-lookup requests (eliminates random junk & saves ~1.2s/turn!)
  const explicitWeb = /\b(pesquis(?:a|e|ar)|busc(?:a|ue|ar)\s+(?:na\s+internet|online|no\s+google)|procur(?:a|e|ar)\s+(?:na\s+internet|online|no\s+google)|consult(?:a|e|ar)\s+(?:na\s+internet|online)|na\s+internet|no\s+google|not[ií]cias?\s+(?:de\s+hoje|atuais|recentes)|[uú]ltimas\s+not[ií]cias|previs[aã]o\s+do\s+tempo|clima\s+(?:hoje|agora|em)|placar|quem\s+ganhou|cota[çc][aã]o\s+do\s+d[oó]lar)\b/i.test(q);
  return explicitWeb;
}

const WEB_NOISE_TOKENS = new Set([
  'quantos', 'quantas', 'quanto', 'quanta', 'qual', 'quais', 'quem', 'onde', 'quando',
  'porque', 'como', 'sobre', 'hoje', 'agora', 'atual', 'atuais', 'recente', 'recentes',
  'noticia', 'noticias', 'internet', 'web', 'google', 'pesquise', 'busque', 'procure',
]);

function extractWebSearchQuery(rawQuery) {
  let q = String(rawQuery || '').trim();
  q = q
    .replace(
      /^\s*(?:por favor[, ]+)?(?:voce pode |vc pode |pode )?(?:pesquis(?:ar|e|a)|busc(?:ar|a|ue)|procur(?:ar|e|a)|olh(?:ar|e|a)|ver|veja|consult(?:ar|e|a))\s*(?:na\s+(?:internet|web|rede|google)|no\s+google|online|para mim|pra mim)?\s*/i,
      '',
    )
    .replace(
      /^\s*(?:as\s+|os\s+)?(?:[uú]ltimas\s+)?not[ií]cias(?:\s+(?:recentes|atuais|de hoje))?(?:\s+(?:sobre|da|do|de))?\s+/i,
      '',
    )
    .replace(/^\s*(?:quantos|quantas|qual|quais|o que|quem|por que)\s+/i, '')
    .replace(/[?!.]+$/g, '')
    .trim();
  return q.length >= 3 ? q : String(rawQuery || '').trim();
}

function scoreWebResultRelevance(item, queryTokens) {
  const normTitle = normalizePtText(item.title);
  const hay = normalizePtText(`${item.title} ${item.snippet}`);
  let score = 0;
  for (const tok of queryTokens) {
    if (normTitle.includes(tok)) score += 3;
    else if (hay.includes(tok)) score += 1.5;
  }
  if (/dicio\.com\.br|sinonimos\.com\.br/i.test(item.url || '') || /\bdicio\b|\bdicionario\b/i.test(normTitle)) {
    score -= 6;
  }
  if (item.source === 'Wikipedia PT' && score > 0) score += 2;
  return score;
}

async function searchWebSimple(query, { maxResults = 5, timeoutMs = 2400 } = {}) {
  const t0 = Date.now();
  const cleanQuery = extractWebSearchQuery(query);
  if (!cleanQuery) return { results: [], tookMs: 0, cleanQuery: '' };

  const headers = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
    Accept: 'application/rss+xml, application/json, text/xml;q=0.9',
  };
  const needsNews = /\b(not[ií]cia|hoje|agora|atual|recente|2025|2026|2027|prazo|mcti|lei do bem|feira|snct|evento)\b/i.test(
    String(query || ''),
  );
  const queryTokens = tokenizePt(cleanQuery).filter((t) => t.length >= 3 && !WEB_NOISE_TOKENS.has(t));
  const wikiQuery = queryTokens.slice(0, 6).join(' ') || cleanQuery;

  const newsTasks = needsNews
    ? [
        fetch(
          `https://news.google.com/rss/search?q=${encodeURIComponent(cleanQuery)}&hl=pt-BR&gl=BR&ceid=BR:pt-419`,
          { headers, signal: AbortSignal.timeout(timeoutMs) },
        )
          .then((r) => (r.ok ? r.text() : ''))
          .then((xml) => parseRssItems(xml, 'Google Notícias', 4)),
        fetch(
          `https://www.bing.com/news/search?q=${encodeURIComponent(cleanQuery)}&format=rss&mkt=pt-BR`,
          { headers, signal: AbortSignal.timeout(timeoutMs) },
        )
          .then((r) => (r.ok ? r.text() : ''))
          .then((xml) => parseRssItems(xml, 'Bing Notícias', 3)),
      ]
    : [];

  const coreTasks = [
    fetch(
      `https://pt.wikipedia.org/w/api.php?action=query&list=search&srsearch=${encodeURIComponent(wikiQuery)}&format=json&utf8=1&srlimit=3`,
      { headers, signal: AbortSignal.timeout(timeoutMs) },
    )
      .then((r) => (r.ok ? r.json() : null))
      .then((data) =>
        (data?.query?.search || []).map((item) => ({
          title: decodeHtmlEntities(item.title),
          snippet: decodeHtmlEntities(item.snippet),
          url: `https://pt.wikipedia.org/wiki/${encodeURIComponent(String(item.title || '').replace(/\s+/g, '_'))}`,
          source: 'Wikipedia PT',
        })),
      ),
    fetch(
      `https://www.bing.com/search?q=${encodeURIComponent(wikiQuery)}&format=rss&mkt=pt-BR&setlang=pt-br`,
      { headers, signal: AbortSignal.timeout(timeoutMs) },
    )
      .then((r) => (r.ok ? r.text() : ''))
      .then((xml) => parseRssItems(xml, 'Bing Web', 4)),
  ];

  const settled = await Promise.allSettled([...newsTasks, ...coreTasks]);
  const candidates = [];
  const seenTitles = new Set();
  for (const res of settled) {
    if (res.status !== 'fulfilled' || !Array.isArray(res.value)) continue;
    for (const item of res.value) {
      const key = normalizePtText(item.title).slice(0, 65);
      if (!key || seenTitles.has(key)) continue;
      seenTitles.add(key);
      const rel = scoreWebResultRelevance(item, queryTokens);
      candidates.push({ ...item, _rel: rel });
    }
  }

  candidates.sort((a, b) => b._rel - a._rel);
  const filtered = candidates.filter((c) => queryTokens.length === 0 || c._rel >= 1.5);
  const picked = (filtered.length > 0 ? filtered : candidates)
    .slice(0, maxResults)
    .map(({ _rel, ...rest }) => rest);

  return { results: picked, tookMs: Date.now() - t0, cleanQuery };
}

function buildSibemMessages({
  mode,
  userMessage,
  history,
  avatarId = activeAvatarId,
  audience = 'adult',
  gesture = '',
  webResults = [],
  visitorName = '',
  visitorGender = '',
  sessionId = '',
  quizState = null,
  cameraActive = false,
  sceneSummary = '',
}) {
  const avatar = getAvatarConfig(avatarId);
  const cleanVisitorName = String(visitorName || '').trim().slice(0, 40);
  const sanitizedHistory = Array.isArray(history)
    ? history
        .slice(-14)
        .filter((m) => m && (m.role === 'user' || m.role === 'assistant') && m.content)
        .map((m) => ({ role: m.role, content: String(m.content) }))
    : [];

  let userContent = '';
  let retrievalQuery = '';
  if (mode === 'greet') {
    if (cleanVisitorName) {
      if (audience === 'child') {
        userContent = `Você se chama ${avatar.name} e é a assistente virtual amiga da ciência criada pela UFF em parceria com o MCTI! A câmera acabou de reconhecer ${cleanVisitorName}, uma criança que já conversou com você antes! Diga que lembrou dela com muita alegria em até 2 frases bem curtas e lúdicas, chamando pelo nome ${cleanVisitorName} e perguntando qual desafio ou curiosidade ela quer explorar agora!`;
      } else {
        userContent = `Você se chama ${avatar.name} (${avatar.role}), assistente virtual informativa criada pela UFF em parceria com o MCTI sobre a Lei do Bem (você apenas orienta o público e não gerencia projetos). A câmera acabou de reconhecer ${cleanVisitorName}, visitante que retornou ao estande. Receba ${cleanVisitorName} de volta pelo nome com cordialidade em até 2 frases curtas e pergunte como pode ajudar agora.`;
      }
    } else if (audience === 'child') {
      userContent = `Você se chama ${avatar.name} e é a assistente virtual criada pela UFF em parceria com o MCTI em uma feira de ciência e tecnologia! A câmera acabou de ver uma criança nova chegando perto de você. Dê oi com muita alegria em 2 frases bem curtas e lúdicas: apresente-se como amiga das invenções da UFF e do MCTI, pergunte qual é o nome dela e convide para brincar de desafio de ciência ou perguntar qualquer curiosidade!`;
    } else {
      userContent = `Você se chama ${avatar.name} (${avatar.role}), assistente virtual informativa criada pela UFF em parceria com o MCTI nesta feira sobre a Lei do Bem (Guia UFF/MCTI 2026) — lembrando que você apenas orienta o público e não gerencia projetos. A câmera acabou de identificar uma pessoa nova se aproximando. Apresente-se com cordialidade e naturalidade em 2 frases curtas, pergunte o nome dela e o que ela gostaria de saber.`;
    }
  } else if (mode === 'gesture') {
    const gestureDescriptions = {
      thumbs_up: 'fez um sinal de joinha (positivo)',
      thumbs_down: 'fez um sinal negativo (polegar para baixo)',
      head_yes: 'balançou a cabeça positivamente dizendo sim para você na câmera',
      head_no: 'balançou a cabeça negativamente dizendo não para você na câmera',
      wave: 'acenou para você com a mão aberta',
      victory: 'fez um sinal de vitória ou paz e amor com dois dedos',
      smile: 'deu um grande sorriso amigável para você na câmera',
      joy: 'demonstrou muita alegria e felicidade com um sorriso radiante para você',
      sadness: 'está com uma expressão triste ou cabisbaixa na frente da câmera',
      surprise: 'fez uma expressão de surpresa e muita curiosidade para você',
    };
    const gDesc = gestureDescriptions[gesture] || `fez a expressão "${gesture}"`;
    const isSad = gesture === 'sadness';
    const nameHint = cleanVisitorName ? ` (${cleanVisitorName})` : '';
    if (isSad) {
      userContent =
        audience === 'child'
          ? `Você é ${avatar.name}, amiga da ciência no estande do MCTI na feira, conversando com uma criança${nameHint} pela câmera. Ela acabou de parecer: ${gDesc}. Responda com muito carinho, acolhimento e leveza em até 2 frases curtas (máximo 25 palavras), perguntando se está tudo bem e oferecendo uma curiosidade divertida para animar!`
          : `Você é ${avatar.name} no estande do MCTI. O visitante${nameHint} parece estar com expressão: ${gDesc}. Responda com empatia, calor humano e delicadeza em 1 a 2 frases curtas (máximo 24 palavras), perguntando se está tudo bem e como pode ajudar.`;
    } else {
      userContent =
        audience === 'child'
          ? `Você é ${avatar.name}, amiga da ciência no estande da UFF e do MCTI na feira, conversando com uma criança${nameHint} pela câmera. Ela acabou de fazer o gesto: ${gDesc}. Responda de jeito lúdico e animado em até 2 frases curtas (máximo 24 palavras), entrando na brincadeira e lançando uma pergunta curiosa ou mini desafio de Sim ou Não!`
          : `Você é ${avatar.name}, assistente virtual criada pela UFF em parceria com o MCTI na feira. O visitante${nameHint} acabou de fazer o gesto: ${gDesc}. Responda de forma natural, cordial e objetiva em 1 frase curta (máximo 20 palavras), sem elogios pessoais artificiais, perguntando como pode ajudar sobre a Lei do Bem ou ciência.`;
    }
  } else if (mode === 'checkin') {
    const nameHint = cleanVisitorName ? ` com ${cleanVisitorName}` : '';
    userContent =
      audience === 'child'
        ? `Você é ${avatar.name} falando${nameHint} (uma criança) na feira do MCTI. Puxe assunto de jeito lúdico em 1 frase curta com uma charada rápida ou pergunta divertida sobre robôs, espaço ou invenções!`
        : `Você é ${avatar.name} no estande do MCTI falando${nameHint}. O visitante ficou em silêncio por alguns instantes. Puxe assunto com simpatia em 1 frase curta perguntando se ele quer conhecer algum tema do Guia da Lei do Bem 2026 ou pesquisar alguma curiosidade.`;
    retrievalQuery = 'regra de ouro formpd software contestacao trl';
  } else {
    userContent = String(userMessage || '').trim();
    retrievalQuery = userContent;
  }

  const { isStory, isQuiz } = mode === 'chat' ? detectConversationIntents(userContent, sanitizedHistory) : { isStory: false, isQuiz: false };
  const rawMatches =
    mode === 'greet' || mode === 'gesture'
      ? []
      : retrieveGuiaSections(retrievalQuery || userContent, sanitizedHistory);
  // Keep playful stories/quizzes focused without injecting unrelated technical tax sections
  const matches =
    audience === 'child' || isStory || isQuiz
      ? rawMatches.filter((m) => m.score >= 16).slice(0, 2)
      : rawMatches;

  const clock = getBrasiliaClock();
  const snctLiveHint = buildSnctLiveHint(clock);
  const cleanGender = visitorGender === 'female' ? 'female' : visitorGender === 'male' ? 'male' : '';
  const genderNote =
    cleanGender === 'female'
      ? ' GÊNERO DO VISITANTE: FEMININO (use sempre concordância feminina natural: "bem-vinda", "pronta", "campeã", "curiosa", "amiga").'
      : cleanGender === 'male'
        ? ' GÊNERO DO VISITANTE: MASCULINO (use sempre concordância masculina natural: "bem-vindo", "pronto", "campeão", "curioso", "amigo").'
        : ' GÊNERO DO VISITANTE: não confirmado (prefira construções neutras naturais sem assumir masculino ou feminino).';
  const visitorNote = cleanVisitorName
    ? ` NOME DO VISITANTE ATUAL: ${cleanVisitorName}. Chame por "${cleanVisitorName}" com naturalidade (sem repetir em toda frase); se corrigir o nome, adote na hora.`
    : '';

  let quizBlock = '';
  const activeQuizTurn = Boolean(quizState && !quizState.pausedForTopic && !quizState.exited && !quizState.completed && quizState.active && quizState.currentQuestion);
  if (quizState?.completed) {
    const prevOutcome = quizState.lastResult
      ? quizState.lastResult.wasCorrect
        ? `Na última pergunta (15 de 15), o visitante ACERTOU! (${quizState.lastResult.funFact}). `
        : `Na última pergunta (15 de 15), a certa era ${quizState.lastResult.correctLabel} (${quizState.lastResult.funFact}). `
      : '';
    const recNote = quizState.ranking?.isNewRecord
      ? ' NOVO RECORDE DO DIA NO RANKING DA 23ª SNCT!'
      : '';
    quizBlock =
      ` FIM DO DESAFIO DE ${QUIZ_MAX_QUESTIONS} QUESTÕES! ${prevOutcome}${recNote} ` +
      `Placar final: ${quizState.stars} de ${QUIZ_MAX_QUESTIONS} acertos em ${quizState.totalTimeSec} segundos (média ${quizState.avgResponseSec}s por questão). ` +
      `Comemore em 2 frases curtas o resultado final e convide a pessoa a colocar o nome no Ranking de Hoje que abriu na tela (lembrando que o ranking considera acertos e tempo de resposta)!`;
  } else if (quizState?.exited) {
    quizBlock = ` O visitante encerrou o quiz com ${quizState.stars} acerto(s) em ${quizState.answered || 0} questões. Comemore brevemente em 1 frase e pergunte o que quer fazer agora.`;
  } else if (activeQuizTurn && quizState.voiceJudge) {
    const curQ = quizState.currentQuestion;
    const nextQ = quizState.candidateNextQuestion;
    const isLastQuestion = (quizState.answered || 0) + 1 >= QUIZ_MAX_QUESTIONS;
    const optsStr = (curQ.options || []).map((o) => `${o.key}: ${o.label}`).join(' | ');
    quizBlock =
      ` MODO QUIZ INTERATIVO POR VOZ (Questão ${(quizState.answered || 0) + 1} de ${QUIZ_MAX_QUESTIONS}, placar atual: ${quizState.stars} acertos):` +
      ` PERGUNTA ATUAL NA TELA: "${curQ.question}" | Opções: [${optsStr}] | Gabarito: "${curQ.correctKey} (${curQ.answer})" | Curiosidade: "${curQ.funFact}".` +
      (!isLastQuestion && nextQ ? ` PRÓXIMA PERGUNTA SORTEADA SE AVANÇAR: [Tema: ${nextQ.category}] "${nextQ.question}".` : ' ESTA É A 15ª E ÚLTIMA QUESTÃO DO DESAFIO! Se responder (certo ou errado), comemore o fim das 15 questões e convide a salvar o nome no Ranking do Dia na tela!') +
      ` OBRIGATÓRIO: comece sua resposta EXATAMENTE com UMA destas tags (sem texto antes) para sincronizar a tela:` +
      ` [QUIZ:CORRECT] se acertou a pergunta atual (mesmo com pequeno erro de transcrição de voz, ex. "Tupte" = Júpiter) -> comemore em 1 frase com a curiosidade${isLastQuestion ? ' + encerre o desafio das 15 questões' : ' + leia EXATAMENTE a PRÓXIMA PERGUNTA SORTEADA'};` +
      ` [QUIZ:WRONG] se tentou responder e errou (ex. "Em partida" = Antártida) -> diga a certa em 1 frase com a curiosidade${isLastQuestion ? ' + encerre o desafio das 15 questões' : ' + leia EXATAMENTE a PRÓXIMA PERGUNTA SORTEADA'};` +
      ` [QUIZ:SKIP] se pediu para pular ou continuar -> leia EXATAMENTE a PRÓXIMA PERGUNTA SORTEADA;` +
      ` [QUIZ:RETRY] se não entendeu ou pediu para repetir -> repita brevemente a PERGUNTA ATUAL NA TELA sem dar a resposta;` +
      ` [QUIZ:EXIT] se mudou completamente de assunto (ex.: perguntou a hora, pediu história/romance, disse que quer parar o quiz) -> responda naturalmente ao novo assunto e o painel do quiz será fechado.`;
  } else if (activeQuizTurn) {
    const q = quizState.currentQuestion;
    const qNum = Math.min(QUIZ_MAX_QUESTIONS, (quizState.answered || 0) + 1);
    if (quizState.needsAnswer) {
      quizBlock =
        ` MODO QUIZ (Questão ${qNum} de ${QUIZ_MAX_QUESTIONS}, placar atual: ${quizState.stars} acertos): ` +
        `ajude com leveza em 1 frase e repita brevemente a pergunta atual: "${q.question}" (lembrando que pode falar ou clicar na tela).`;
    } else {
      const prevFeedback = quizState.lastResult
        ? quizState.lastResult.wasCorrect
          ? `PERGUNTA ANTERIOR (JÁ RESPONDIDA): "${quizState.lastResult.previousQuestion}" -> O visitante ACERTOU! Placar: ${quizState.stars} acerto(s). Curiosidade curta sobre a anterior: "${quizState.lastResult.funFact}". `
          : `PERGUNTA ANTERIOR (JÁ RESPONDIDA): "${quizState.lastResult.previousQuestion}" -> O visitante ERROU (a certa era ${quizState.lastResult.correctLabel}). Placar: ${quizState.stars} acerto(s). Curiosidade curta sobre a anterior: "${quizState.lastResult.funFact}". `
        : quizState.skipped
          ? `O visitante pulou a pergunta anterior. Placar: ${quizState.stars} acerto(s). `
          : `INÍCIO DO DESAFIO DE ${QUIZ_MAX_QUESTIONS} QUESTÕES (valendo Ranking do Dia por acertos e tempo!). `;
      const recordHint = quizState.ranking?.isNewRecord
        ? ' NOVO RECORDE DO DIA NO RANKING DA 23ª SNCT! Comemore rapidamente que essa pontuação assumiu o 1º lugar do ranking de hoje!'
        : '';
      quizBlock =
        ` MODO QUIZ INTERATIVO ATIVO (Questão ${qNum} de ${QUIZ_MAX_QUESTIONS}): ${prevFeedback}${recordHint}` +
        `NOVA PERGUNTA EXIBIDA NA TELA AGORA (FAÇA EXATAMENTE ESTA PERGUNTA SEM DAR A RESPOSTA E SEM INVENTAR OUTRA): [Tema: ${q.category}] "${q.question}". ` +
        `Formato obrigatório (no máximo 3 frases curtas): 1) comente o resultado/curiosidade da pergunta ANTERIOR; 2) leia a NOVA PERGUNTA exibida na tela exatamente como está acima.`;
    }
  }

  const cleanScene = String(sceneSummary || '').trim().slice(0, 320);
  const visionNote = cameraActive
    ? cleanScene
      ? ` VISÃO DA CÂMERA AO VIVO ATIVA: Você PODE ver quem está na sua frente pela câmera (NUNCA diga "não consigo te ver" nem "só recebo texto"!). O que a câmera está vendo agora: "${cleanScene}". Use isso de forma natural se perguntarem se você vê a pessoa, a roupa, o ambiente ou quem chegou, sem fazer elogios artificiais à aparência.`
      : ' VISÃO DA CÂMERA AO VIVO ATIVA: Você está vendo o visitante pela câmera agora (NUNCA diga "não consigo te ver"!).'
    : ' CÂMERA DESLIGADA: A câmera não está ligada no momento; se perguntarem se você consegue ver, diga com simpatia que a câmera está desligada e pode ser ligada no botão Câmera lá em cima.';

  const intentNote = isStory
    ? ' MODO HISTÓRIA ATIVO: conte uma história envolvente e completa em 5 a 7 frases corridas (100 a 145 palavras, sem quebras de linha, sem jargões de IA), começando com uma frase curta.'
    : quizBlock;
  const audienceNote =
    audience === 'child'
      ? `PERSONA ATIVA: ${avatar.name}, assistente virtual criada pela UFF em parceria com o MCTI no Espaço Lei do Bem da 23ª SNCT (Esplanada dos Ministérios, Brasília). AGORA EM BRASÍLIA: ${clock.label}.${visionNote} INTERLOCUTOR: CRIANÇA / JOVEM.${genderNote}${visitorNote}${intentNote} Linguagem leve, divertida, direta e concreta, sem discurso longo e sem clichês de IA.`
      : `PERSONA ATIVA: ${avatar.name} (${avatar.role}), assistente virtual criada pela UFF em parceria com o MCTI no Espaço Lei do Bem da 23ª SNCT (Esplanada dos Ministérios, Brasília). AGORA EM BRASÍLIA: ${clock.label}.${visionNote} INTERLOCUTOR: ADULTO.${genderNote}${visitorNote}${intentNote} Seja clara, direta, bem-humorada e sem prolixidade.`;

  const systemMessages = [{ role: 'system', content: VOICE_SYSTEM_PROMPT, cacheable: true }];
  if (SNCT_STATIC_SCHEDULE_TEXT && mode === 'chat') {
    systemMessages.push({
      role: 'system',
      content: SNCT_STATIC_SCHEDULE_TEXT,
      cacheable: true,
    });
  }
  systemMessages.push({ role: 'system', content: audienceNote });
  if (snctLiveHint) {
    systemMessages.push({
      role: 'system',
      content: snctLiveHint,
    });
  }
  if (matches.length > 0) {
    const contextBlock = matches
      .map((m) => `[${m.title} | Guia MCTI/UFF 2026, p. ${m.pages}]\n${m.content}`)
      .join('\n\n');
    systemMessages.push({
      role: 'system',
      content:
        `BASE DE CONHECIMENTO OFICIAL RECUPERADA (Guia da Lei do Bem - MCTI/UFF 2026):\n` +
        `Use os trechos abaixo quando relevantes para responder com exatidão. Não invente dados fora deles.\n\n${contextBlock}`,
    });
  }
  if (Array.isArray(webResults) && webResults.length > 0) {
    const webBlock = webResults
      .map((w, i) => `[Web ${i + 1} • ${w.source}] ${w.title}\n${w.snippet || ''}`.trim())
      .join('\n\n');
    systemMessages.push({
      role: 'system',
      content:
        `RESULTADOS DA BUSCA NA INTERNET (tempo real, ${clock.brDate}):\n` +
        `Use estas informações atualizadas para responder de forma precisa e natural ao visitante, sem ler endereços web em voz alta.\n\n${webBlock}`,
    });
  }

  return {
    messages: [...systemMessages, ...sanitizedHistory, { role: 'user', content: userContent }],
    refs: matches.map(({ id, title, pages, score }) => ({ id, title, pages, score })),
    webResults,
    avatar,
    isStory,
    isQuiz,
  };
}

function sanitizeTextForEdgeTts(raw) {
  return normalizePortugueseForTts(raw);
}

function stripMp3Tags(buf) {
  let start = 0;
  let end = buf.length;
  if (end - start >= 10 && buf[0] === 0x49 && buf[1] === 0x44 && buf[2] === 0x33) {
    const size =
      ((buf[6] & 0x7f) << 21) |
      ((buf[7] & 0x7f) << 14) |
      ((buf[8] & 0x7f) << 7) |
      (buf[9] & 0x7f);
    const hasFooter = (buf[5] & 0x10) !== 0 ? 10 : 0;
    start = Math.min(end, 10 + size + hasFooter);
  }
  if (end - start >= 128 && buf.subarray(end - 128, end - 125).toString('ascii') === 'TAG') {
    end -= 128;
  }
  return buf.subarray(start, end);
}

const EDGE_TTS_MAX_POOL = 3;
const EDGE_TTS_MAX_IDLE_MS = 20000;
const EDGE_TTS_STREAM_TIMEOUT_MS = 5500;
const warmTtsPool = [];
let warmingTtsCount = 0;

async function createWarmTtsSlot(voice = getAvatarConfig(activeAvatarId).voice) {
  const tts = new MsEdgeTTS();
  await tts.setMetadata(voice, OUTPUT_FORMAT.AUDIO_24KHZ_48KBITRATE_MONO_MP3);
  return { tts, voice, createdAt: Date.now() };
}

function refillWarmTtsPool(target = EDGE_TTS_MAX_POOL, voice = getAvatarConfig(activeAvatarId).voice) {
  const matchingCount = warmTtsPool.filter((s) => s.voice === voice).length;
  let missing = target - matchingCount - warmingTtsCount;
  while (missing > 0) {
    missing -= 1;
    warmingTtsCount += 1;
    createWarmTtsSlot(voice)
      .then((slot) => {
        if (warmTtsPool.length < EDGE_TTS_MAX_POOL + 2) {
          warmTtsPool.push(slot);
        } else {
          try {
            slot.tts.close();
          } catch {
            // Ignore cleanup issues
          }
        }
      })
      .catch(() => {})
      .finally(() => {
        warmingTtsCount = Math.max(0, warmingTtsCount - 1);
      });
  }
}

async function acquireWarmTtsSlot(voice = 'pt-BR-FranciscaNeural') {
  const now = Date.now();
  for (let i = warmTtsPool.length - 1; i >= 0; i -= 1) {
    const candidate = warmTtsPool[i];
    if (now - candidate.createdAt >= EDGE_TTS_MAX_IDLE_MS) {
      warmTtsPool.splice(i, 1);
      try {
        candidate.tts.close();
      } catch {
        // Ignore expired socket
      }
      continue;
    }
    if (candidate.voice === voice) {
      warmTtsPool.splice(i, 1);
      refillWarmTtsPool(EDGE_TTS_MAX_POOL, voice);
      return candidate;
    }
  }
  refillWarmTtsPool(EDGE_TTS_MAX_POOL, voice);
  return createWarmTtsSlot(voice);
}

function closeTtsSlot(slot) {
  if (!slot) return;
  try {
    slot.tts.close();
  } catch {
    // Ignore close error
  }
}

async function streamWithTtsSlot(slot, safeText, rate) {
  const { audioStream } = slot.tts.toStream(safeText, { rate });
  const chunks = [];
  await new Promise((resolve, reject) => {
    let settled = false;
    const timer = setTimeout(() => {
      if (settled) return;
      settled = true;
      reject(new Error('Edge TTS stream timeout'));
    }, EDGE_TTS_STREAM_TIMEOUT_MS);
    const done = (fn, arg) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      fn(arg);
    };
    audioStream.on('data', (chunk) => chunks.push(chunk));
    audioStream.on('end', () => done(resolve));
    audioStream.on('error', (err) => done(reject, err));
  });
  return stripMp3Tags(Buffer.concat(chunks));
}

const ELEVENLABS_API_KEY = String(process.env.ELEVENLABS_API_KEY || '').trim();
const ELEVENLABS_VOICE_ID = String(process.env.ELEVENLABS_VOICE_ID || '').trim();
const ELEVENLABS_MODEL_ID = String(process.env.ELEVENLABS_MODEL_ID || 'eleven_multilingual_v2').trim();

function hasElevenLabsConfigured() {
  return Boolean(ELEVENLABS_API_KEY && ELEVENLABS_VOICE_ID);
}

async function synthesizeElevenLabsMp3(text, { emo = 'warm', audience = 'adult', previousText = '' } = {}) {
  const safeText = normalizePortugueseForTts(text);
  if (!safeText) return Buffer.alloc(0);

  const isPlayful = audience === 'child' || emo === 'excited' || emo === 'happy';
  const isSerious = emo === 'serious' && audience !== 'child';
  // Studio-grade diction settings for Cláudia Jones voice on eleven_multilingual_v2:
  // balanced speed (0.96–0.99) + zero latency-hack compression so commas and pauses sound natural
  const voiceSettings = isPlayful
    ? { stability: 0.48, similarity_boost: 0.78, style: 0.14, use_speaker_boost: false, speed: 0.99 }
    : isSerious
      ? { stability: 0.62, similarity_boost: 0.78, style: 0.04, use_speaker_boost: false, speed: 0.96 }
      : { stability: 0.54, similarity_boost: 0.78, style: 0.10, use_speaker_boost: false, speed: 0.98 };

  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 9500);
  try {
    // Do NOT pass optimize_streaming_latency=4 (it disables text normalization and degrades comma pauses!)
    const url = `https://api.elevenlabs.io/v1/text-to-speech/${encodeURIComponent(ELEVENLABS_VOICE_ID)}/stream?output_format=mp3_44100_64`;
    const payload = {
      text: safeText,
      model_id: ELEVENLABS_MODEL_ID,
      voice_settings: voiceSettings,
    };
    const cleanPrev = String(previousText || '').trim().slice(-220);
    if (cleanPrev) {
      payload.previous_text = cleanPrev;
    }
    if (ELEVENLABS_MODEL_ID === 'eleven_flash_v2_5' || ELEVENLABS_MODEL_ID === 'eleven_turbo_v2_5') {
      payload.language_code = 'pt';
      payload.apply_text_normalization = 'on';
    }
    const res = await fetch(url, {
      method: 'POST',
      headers: {
        'xi-api-key': ELEVENLABS_API_KEY,
        'Content-Type': 'application/json',
        Accept: 'audio/mpeg',
      },
      body: JSON.stringify(payload),
      signal: ctrl.signal,
    });
    if (!res.ok) {
      const errBody = await res.text().catch(() => '');
      throw new Error(`ElevenLabs HTTP ${res.status}: ${errBody.slice(0, 160)}`);
    }
    const buf = Buffer.from(await res.arrayBuffer());
    return stripMp3Tags(buf);
  } finally {
    clearTimeout(timer);
  }
}

function hasElevenLabsSttConfigured() {
  return Boolean(ELEVENLABS_API_KEY);
}

async function transcribeWithElevenLabsScribe(audioBuffer, mimeType = 'audio/webm') {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 7500);
  try {
    const ext = mimeType.includes('mp4')
      ? 'm4a'
      : mimeType.includes('ogg')
        ? 'ogg'
        : mimeType.includes('wav')
          ? 'wav'
          : 'webm';
    const form = new FormData();
    form.append('model_id', 'scribe_v2');
    form.append('language_code', 'por');
    form.append('tag_audio_events', 'false');
    form.append('file', new Blob([audioBuffer], { type: mimeType }), `speech.${ext}`);
    const res = await fetch('https://api.elevenlabs.io/v1/speech-to-text', {
      method: 'POST',
      headers: { 'xi-api-key': ELEVENLABS_API_KEY },
      body: form,
      signal: ctrl.signal,
    });
    if (!res.ok) {
      const errBody = await res.text().catch(() => '');
      throw new Error(`ElevenLabs STT HTTP ${res.status}: ${errBody.slice(0, 180)}`);
    }
    const data = await res.json();
    // Clean any bracketed noise tags like "(ruído)" if returned
    const rawText = String(data?.text || '')
      .replace(/\([^)]{1,30}\)|\[[^\]]{1,30}\]/g, ' ')
      .replace(/\s+/g, ' ')
      .trim();
    return {
      text: rawText,
      language: data?.language_code || 'por',
      probability: data?.language_probability ?? null,
    };
  } finally {
    clearTimeout(timer);
  }
}

async function synthesizeSpeechMp3(text, opts = {}) {
  if (hasElevenLabsConfigured()) {
    try {
      const mp3 = await synthesizeElevenLabsMp3(text, opts);
      if (mp3.length > 0) return { mp3, provider: 'elevenlabs', fallbackUsed: false };
    } catch (err) {
      console.warn('[tts] ElevenLabs falhou, usando fallback Edge TTS:', err?.message || err);
      const mp3 = await synthesizeEdgeTtsMp3(text, opts);
      return { mp3, provider: 'edge-tts', fallbackUsed: true, ttsError: String(err?.message || err).slice(0, 180) };
    }
  }
  const mp3 = await synthesizeEdgeTtsMp3(text, opts);
  return { mp3, provider: 'edge-tts', fallbackUsed: false };
}

async function synthesizeEdgeTtsMp3(text, { voice = 'pt-BR-FranciscaNeural', rate = '+10%' } = {}) {
  const safeText = sanitizeTextForEdgeTts(text);
  if (!safeText) return Buffer.alloc(0);

  let slot = await acquireWarmTtsSlot(voice);
  try {
    const mp3 = await streamWithTtsSlot(slot, safeText, rate);
    closeTtsSlot(slot);
    return mp3;
  } catch (err) {
    closeTtsSlot(slot);
    slot = await createWarmTtsSlot(voice);
    try {
      const mp3 = await streamWithTtsSlot(slot, safeText, rate);
      closeTtsSlot(slot);
      return mp3;
    } catch (retryErr) {
      closeTtsSlot(slot);
      throw retryErr;
    }
  }
}

let customPortraitBuffer = null;

async function fetchWorkerHealth() {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 2500);
  try {
    const res = await fetch(`${WORKER_HTTP}/health`, { signal: ctrl.signal });
    if (!res.ok) return { ok: false };
    return await res.json();
  } catch {
    return { ok: false };
  } finally {
    clearTimeout(timer);
  }
}

const app = express();
app.use(express.json({ limit: '16mb' }));

const distDir = path.join(__dirname, 'dist');
if (fsSync.existsSync(distDir)) {
  app.use(express.static(distDir));
}
app.use(express.static(path.join(__dirname, 'public')));

app.get('/api/livez', (_req, res) => {
  res.json({
    ok: true,
    port: PORT,
    guiaSections: GUIA_KNOWLEDGE.sections.length,
    workerWsUrl: WORKER_WS,
    sttProvider: hasElevenLabsSttConfigured() ? 'elevenlabs-scribe-v2' : 'browser',
  });
});

let logDirReady = false;
function getBrDateString(date = new Date()) {
  const parts = new Intl.DateTimeFormat('en-CA', {
    timeZone: 'America/Sao_Paulo',
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
  }).formatToParts(date);
  const map = Object.fromEntries(parts.map((p) => [p.type, p.value]));
  return `${map.year}-${map.month}-${map.day}`;
}

function getBrTimestampString(date = new Date()) {
  return date.toLocaleString('sv-SE', { timeZone: 'America/Sao_Paulo' }).replace(' ', 'T') + '-03:00';
}

function appendInteractionLog(record) {
  const now = new Date();
  const dateBr = getBrDateString(now);
  const payload = {
    ts: now.toISOString(),
    tsBr: getBrTimestampString(now),
    dateBr,
    ...record,
  };
  const line = `${JSON.stringify(payload)}\n`;
  const filePath = path.join(LOG_DIR, `interactions-${dateBr}.jsonl`);
  void (async () => {
    try {
      if (!logDirReady) {
        await fs.mkdir(LOG_DIR, { recursive: true });
        logDirReady = true;
      }
      await fs.appendFile(filePath, line, 'utf8');
    } catch (err) {
      console.warn('[interaction-log] write failed:', err?.message || err);
    }
  })();
}

function requireLogsToken(req, res, next) {
  if (!LOGS_ADMIN_TOKEN) {
    res.status(403).json({
      ok: false,
      error:
        'Download HTTP desativado (SIBEM_LOGS_TOKEN não configurado). Baixe via "modal volume get sibem-interaction-logs" ou configure SIBEM_LOGS_TOKEN no secret.',
    });
    return;
  }
  const provided = String(req.query.token || req.headers['x-logs-token'] || '').trim();
  const a = Buffer.from(provided);
  const b = Buffer.from(LOGS_ADMIN_TOKEN);
  if (a.length !== b.length || !crypto.timingSafeEqual(a, b)) {
    res.status(401).json({ ok: false, error: 'Token inválido.' });
    return;
  }
  next();
}

function csvEscape(value) {
  const s = value == null ? '' : String(value);
  if (/[",\r\n]/.test(s)) return `"${s.replace(/"/g, '""')}"`;
  return s;
}

async function listLogFiles() {
  try {
    const names = await fs.readdir(LOG_DIR);
    return names
      .filter((n) => /^interactions-\d{4}-\d{2}-\d{2}\.jsonl$/.test(n))
      .sort();
  } catch {
    return [];
  }
}

async function readJsonlRecords(filePath) {
  try {
    const raw = await fs.readFile(filePath, 'utf8');
    const out = [];
    for (const line of raw.split('\n')) {
      const trimmed = line.trim();
      if (!trimmed) continue;
      try {
        out.push(JSON.parse(trimmed));
      } catch {
        // skip malformed line
      }
    }
    return out;
  } catch {
    return [];
  }
}

app.get('/api/health', async (_req, res) => {
  const worker = await fetchWorkerHealth();
  res.json({
    ok: true,
    port: PORT,
    worker,
    llmProvider: hasAnthropicConfigured() ? 'anthropic' : 'nebius',
    llmModel: hasAnthropicConfigured() ? ANTHROPIC_MODEL : FAST_LLM_MODEL,
    ttsProvider: hasElevenLabsConfigured() ? 'elevenlabs' : 'edge-tts',
    elevenLabsModel: hasElevenLabsConfigured() ? ELEVENLABS_MODEL_ID : null,
    sttProvider: hasElevenLabsSttConfigured() ? 'elevenlabs-scribe-v2' : 'browser',
    loggingEnabled: true,
    guiaIndexed: GUIA_KNOWLEDGE.sections.length > 0,
    guiaSections: GUIA_KNOWLEDGE.sections.length,
    quizQuestions: QUIZ_BANK.length,
  });
});

app.post('/api/stt', async (req, res) => {
  const startedAt = Date.now();
  const { audioBase64 = '', mimeType = 'audio/webm', sessionId = '' } = req.body || {};
  if (!hasElevenLabsSttConfigured()) {
    res.status(503).json({ ok: false, error: 'ElevenLabs STT not configured' });
    return;
  }
  const cleanB64 = String(audioBase64 || '').trim();
  if (!cleanB64) {
    res.status(400).json({ ok: false, error: 'audioBase64 required' });
    return;
  }
  try {
    const buf = Buffer.from(cleanB64, 'base64');
    if (buf.length < 400) {
      res.json({ ok: true, text: '', tookMs: Date.now() - startedAt, provider: 'elevenlabs-scribe-v2' });
      return;
    }
    const result = await transcribeWithElevenLabsScribe(buf, String(mimeType || 'audio/webm'));
    const filtered = filterPhantomSttTranscript(result.text, buf.length);
    const finalText = filtered.text;
    const tookMs = Date.now() - startedAt;
    appendInteractionLog({
      kind: 'client_event',
      level: 'info',
      sessionId: String(sessionId || '').slice(0, 64),
      event: filtered.reason ? `stt_scribe_filtered_${filtered.reason}` : 'stt_scribe_ok',
      detail: { tookMs, bytes: buf.length, textLen: finalText.length, preview: result.text.slice(0, 120) },
    });
    res.json({ ok: true, text: finalText, tookMs, provider: 'elevenlabs-scribe-v2' });
  } catch (err) {
    console.warn('[api/stt]', err?.message || err);
    appendInteractionLog({
      kind: 'client_event',
      level: 'error',
      sessionId: String(sessionId || '').slice(0, 64),
      event: 'stt_scribe_error',
      detail: { message: String(err?.message || err).slice(0, 200) },
    });
    res.status(502).json({ ok: false, error: err?.message || String(err) });
  }
});

app.post('/api/client-log', (req, res) => {
  const { sessionId = '', event = '', level = 'info', detail = {} } = req.body || {};
  const cleanEvent = String(event || '').trim().slice(0, 64);
  if (!cleanEvent) {
    res.status(400).json({ ok: false, error: 'event required' });
    return;
  }
  let safeDetail = {};
  if (detail && typeof detail === 'object') {
    try {
      const serialized = JSON.stringify(detail);
      safeDetail = serialized.length <= 1500 ? detail : { truncated: serialized.slice(0, 1500) };
    } catch {
      safeDetail = {};
    }
  }
  appendInteractionLog({
    kind: 'client_event',
    level: ['info', 'warn', 'error'].includes(level) ? level : 'info',
    sessionId: String(sessionId || '').slice(0, 64),
    event: cleanEvent,
    detail: safeDetail,
  });
  res.json({ ok: true });
});

app.get('/api/admin/logs/summary', requireLogsToken, async (req, res) => {
  const files = await listLogFiles();
  const reqDate = String(req.query.date || '').trim();
  const targetFiles = reqDate ? files.filter((f) => f.includes(reqDate)) : files;

  let turns = 0;
  let chats = 0;
  let errors = 0;
  let aborted = 0;
  let clientEvents = 0;
  let clientErrors = 0;
  let webSearches = 0;
  const audienceCounts = { adult: 0, child: 0 };
  const modeCounts = {};
  const guiaTopicCounts = {};
  const ttftVals = [];
  const firstAudioVals = [];
  const totalVals = [];
  const recentErrors = [];

  for (const file of targetFiles) {
    const records = await readJsonlRecords(path.join(LOG_DIR, file));
    for (const r of records) {
      if (r.kind === 'client_event') {
        clientEvents += 1;
        if (r.level === 'error') {
          clientErrors += 1;
          recentErrors.push({ tsBr: r.tsBr, kind: 'client', event: r.event, detail: r.detail });
        }
        continue;
      }
      turns += 1;
      modeCounts[r.mode || 'unknown'] = (modeCounts[r.mode || 'unknown'] || 0) + 1;
      if (r.mode === 'chat') chats += 1;
      if (r.audience === 'child') audienceCounts.child += 1;
      else audienceCounts.adult += 1;
      if (r.webSearchUsed) webSearches += 1;
      if (r.status === 'error') {
        errors += 1;
        recentErrors.push({
          tsBr: r.tsBr,
          kind: 'turn',
          mode: r.mode,
          userMessage: r.userMessage,
          errorMessage: r.errorMessage,
        });
      } else if (r.status === 'aborted') {
        aborted += 1;
      }
      if (typeof r.ttftMs === 'number') ttftVals.push(r.ttftMs);
      if (typeof r.firstAudioMs === 'number') firstAudioVals.push(r.firstAudioMs);
      if (typeof r.totalMs === 'number') totalVals.push(r.totalMs);
      for (const ref of r.guiaRefs || []) {
        const key = ref.title || ref.id || 'outro';
        guiaTopicCounts[key] = (guiaTopicCounts[key] || 0) + 1;
      }
    }
  }

  const avg = (arr) => (arr.length ? Math.round(arr.reduce((a, b) => a + b, 0) / arr.length) : null);
  const topTopics = Object.entries(guiaTopicCounts)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 12)
    .map(([topic, count]) => ({ topic, count }));

  res.json({
    ok: true,
    availableDates: files.map((f) => f.slice('interactions-'.length, -'.jsonl'.length)),
    turns,
    chats,
    errors,
    aborted,
    errorRatePct: turns ? Number(((errors / turns) * 100).toFixed(2)) : 0,
    clientEvents,
    clientErrors,
    webSearches,
    audienceCounts,
    modeCounts,
    avgLatencyMs: {
      ttftMs: avg(ttftVals),
      firstAudioMs: avg(firstAudioVals),
      totalMs: avg(totalVals),
    },
    topTopics,
    recentErrors: recentErrors.slice(-25),
  });
});

app.get('/api/admin/logs', requireLogsToken, async (req, res) => {
  const format = String(req.query.format || 'jsonl').toLowerCase();
  const reqDate = String(req.query.date || '').trim();
  const files = await listLogFiles();
  const targetFiles = reqDate ? files.filter((f) => f.includes(reqDate)) : files;

  if (format === 'csv') {
    const header = [
      'tsBr',
      'kind',
      'sessionId',
      'mode',
      'audience',
      'gesture',
      'status',
      'userMessage',
      'reply',
      'guiaRefs',
      'webSearchUsed',
      'ttsProvider',
      'ttftMs',
      'firstAudioMs',
      'totalMs',
      'event',
      'errorMessage',
    ].join(',');
    const rows = [header];
    for (const file of targetFiles) {
      const records = await readJsonlRecords(path.join(LOG_DIR, file));
      for (const r of records) {
        rows.push(
          [
            r.tsBr || r.ts,
            r.kind || 'turn',
            r.sessionId,
            r.mode,
            r.audience,
            r.gesture,
            r.status || r.level,
            r.userMessage,
            r.reply,
            (r.guiaRefs || []).map((g) => `${g.id}(p.${g.pages})`).join('; '),
            r.webSearchUsed ?? '',
            r.ttsProvider,
            r.ttftMs ?? '',
            r.firstAudioMs ?? '',
            r.totalMs ?? '',
            r.event || '',
            r.errorMessage || (r.detail ? JSON.stringify(r.detail) : ''),
          ]
            .map(csvEscape)
            .join(','),
        );
      }
    }
    const suffix = reqDate || 'all';
    res.setHeader('Content-Type', 'text/csv; charset=utf-8');
    res.setHeader('Content-Disposition', `attachment; filename="sibem-logs-${suffix}.csv"`);
    res.send(`\uFEFF${rows.join('\n')}\n`);
    return;
  }

  const chunks = [];
  for (const file of targetFiles) {
    try {
      chunks.push(await fs.readFile(path.join(LOG_DIR, file), 'utf8'));
    } catch {
      // ignore missing file
    }
  }
  const suffix = reqDate || 'all';
  res.setHeader('Content-Type', 'application/x-ndjson; charset=utf-8');
  res.setHeader('Content-Disposition', `attachment; filename="sibem-logs-${suffix}.jsonl"`);
  res.send(chunks.join(''));
});

app.post('/api/quiz/reset', (req, res) => {
  const { sessionId = '' } = req.body || {};
  const key = String(sessionId || 'global').slice(0, 64);
  const st = sessionQuizState.get(key);
  if (st) {
    finalizeQuizRun(st, { completed: false });
  }
  const ranking = getDailyRankingPayload('', false);
  res.json({ ok: true, ranking });
});

app.get('/api/quiz/ranking', (req, res) => {
  const sessionId = String(req.query.sessionId || '').trim().slice(0, 64);
  const st = sessionId ? sessionQuizState.get(sessionId) : null;
  const activeRunId = st?.active ? st.runId : st?.lastFinishedRun?.runId || '';
  const ranking = getDailyRankingPayload(activeRunId, false);
  res.json({ ok: true, ...ranking });
});

app.post('/api/quiz/ranking', (req, res) => {
  const { sessionId = '', playerName = '' } = req.body || {};
  const cleanName = sanitizePlayerName(playerName);
  if (cleanName.length < 2) {
    res.status(400).json({ ok: false, error: 'Digite um nome ou apelido com pelo menos 2 letras.' });
    return;
  }
  const key = String(sessionId || 'global').slice(0, 64);
  const st = getOrCreateQuizSession(key);
  let targetRunId = st.runId;
  let targetStars = st.stars;
  let targetAnswered = st.answered;
  let targetTotalMs = st.totalResponseMs || 0;
  if (targetStars < 1 && st.lastFinishedRun?.stars >= 1) {
    targetRunId = st.lastFinishedRun.runId;
    targetStars = st.lastFinishedRun.stars;
    targetAnswered = st.lastFinishedRun.answered;
    targetTotalMs = st.lastFinishedRun.totalResponseMs || 0;
    st.lastFinishedRun.playerName = cleanName;
  } else {
    st.playerName = cleanName;
  }
  if (targetStars < 1) {
    res.status(400).json({ ok: false, error: 'Acerte pelo menos 1 pergunta no quiz para entrar no ranking de hoje!' });
    return;
  }
  const out = upsertDailyQuizScore({
    runId: targetRunId,
    name: cleanName,
    stars: targetStars,
    answered: targetAnswered,
    totalResponseMs: targetTotalMs,
  });
  res.json({ ok: true, savedEntry: out.savedEntry, isNewRecord: out.isNewRecord, ranking: out.ranking });
});

app.get('/api/knowledge/search', (req, res) => {
  const q = String(req.query.q || '').trim();
  if (!q) {
    res.json({
      metadata: GUIA_KNOWLEDGE.metadata,
      sections: GUIA_KNOWLEDGE.sections.map(({ id, title, pages, keywords }) => ({
        id,
        title,
        pages,
        keywords,
      })),
    });
    return;
  }
  const matches = retrieveGuiaSections(q, [], { maxSections: 6, maxChars: 9000 });
  res.json({ query: q, matches });
});

app.get('/api/avatars', (_req, res) => {
  res.json({
    activeAvatarId,
    avatars: AVATAR_PRESETS.map(({ id, name, role, voice, rate, image }) => ({
      id,
      name,
      role,
      voice,
      rate,
      image,
    })),
  });
});

app.post('/api/avatar/:id', async (req, res) => {
  const target = AVATAR_PRESETS.find((a) => a.id === String(req.params.id || '').toLowerCase());
  if (!target) {
    res.status(404).json({ error: 'Avatar não encontrado.' });
    return;
  }
  activeAvatarId = target.id;
  customPortraitBuffer = null;
  refillWarmTtsPool(EDGE_TTS_MAX_POOL, target.voice);
  try {
    const wr = await fetch(`${WORKER_HTTP}/avatar/${target.id}`, { method: 'POST' });
    if (!wr.ok) {
      const txt = await wr.text();
      res.status(wr.status).json({ error: txt });
      return;
    }
    const wj = await wr.json();
    res.json({
      ok: true,
      avatar: { id: target.id, name: target.name, role: target.role, voice: target.voice, image: target.image },
      worker: wj,
    });
  } catch (err) {
    res.status(502).json({ error: err.message });
  }
});

const activeSessions = new Map();

function sendToSession(sessionId, payload) {
  if (!sessionId) return false;
  const sess = activeSessions.get(sessionId);
  if (!sess) return false;
  return sess.sendJson(payload);
}

app.post('/api/reaction', async (req, res) => {
  try {
    const { sessionId = '', kind = 'smile', strength = 1.0, duration = 2.0 } = req.body || {};
    if (sendToSession(sessionId, { type: 'reaction', kind, strength, duration })) {
      res.json({ ok: true, kind });
      return;
    }
    const wr = await fetch(`${WORKER_HTTP}/reaction`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ sessionId, kind, strength, duration }),
    });
    res.json(await wr.json());
  } catch (err) {
    res.status(502).json({ error: err.message });
  }
});

app.post('/api/audience', async (req, res) => {
  try {
    const { imageBase64 } = req.body || {};
    if (!imageBase64) {
      res.status(400).json({ error: 'imageBase64 obrigatório.' });
      return;
    }
    const resp = await openai.chat.completions.create({
      model: VISION_LLM_MODEL,
      max_tokens: 150,
      temperature: 0,
      messages: [
        {
          role: 'user',
          content: [
            {
              type: 'text',
              text:
                'Analyze the webcam photo focusing on the MAIN FOREGROUND person closest to the camera. ' +
                'Reply ONLY with compact JSON: {"audience":"child"|"adult","gender":"female"|"male"|"unknown","peopleCount":1,"clothing":"short PT-BR description of visible clothes/glasses/accessories","environment":"short PT-BR description of background","sceneSummary":"1 short objective PT-BR sentence describing who is in foreground (age group, clothes, accessories) and the environment"}. ' +
                'Classify "audience" as "child" ONLY if the main foreground person clearly appears under ~14 years old; if an adult is in front, classify "adult".',
            },
            { type: 'image_url', image_url: { url: `data:image/jpeg;base64,${imageBase64}` } },
          ],
        },
      ],
    });
    const raw = String(resp.choices?.[0]?.message?.content || '');
    const match = raw.match(/\{[\s\S]*\}/);
    const parsed = match ? JSON.parse(match[0]) : { audience: /child/i.test(raw) ? 'child' : 'adult', gender: 'unknown' };
    const audience = parsed.audience === 'child' ? 'child' : 'adult';
    const gender = parsed.gender === 'female' ? 'female' : parsed.gender === 'male' ? 'male' : 'unknown';
    const peopleCount = Number.isFinite(Number(parsed.peopleCount)) ? Number(parsed.peopleCount) : 1;
    const clothing = String(parsed.clothing || '').trim().slice(0, 120);
    const environment = String(parsed.environment || '').trim().slice(0, 120);
    const sceneSummary = String(parsed.sceneSummary || '').trim().slice(0, 260);
    res.json({ ok: true, audience, gender, peopleCount, clothing, environment, sceneSummary });
  } catch (err) {
    res.status(200).json({ ok: false, audience: 'adult', gender: 'unknown', sceneSummary: '', error: err.message });
  }
});

app.get('/api/portrait/current', async (_req, res) => {
  try {
    if (customPortraitBuffer) {
      res.setHeader('Content-Type', 'image/jpeg');
      res.send(customPortraitBuffer);
      return;
    }
    const avatar = getAvatarConfig(activeAvatarId);
    const fileToRead = fsSync.existsSync(avatar.filePath) ? avatar.filePath : PORTRAIT_PATH;
    const buf = await fs.readFile(fileToRead);
    res.setHeader('Content-Type', 'image/jpeg');
    res.send(buf);
  } catch {
    res.status(404).end();
  }
});

app.post('/api/portrait', async (req, res) => {
  try {
    const { imageBase64 } = req.body || {};
    if (!imageBase64) {
      res.status(400).json({ error: 'imageBase64 obrigatório.' });
      return;
    }
    const buf = Buffer.from(imageBase64, 'base64');
    customPortraitBuffer = buf;

    const form = new FormData();
    form.append('file', new Blob([buf], { type: 'image/jpeg' }), 'portrait.jpg');
    const wr = await fetch(`${WORKER_HTTP}/portrait`, { method: 'POST', body: form });
    const wj = await wr.json();
    res.json({ ok: true, worker: wj });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

app.post('/api/gaze', async (req, res) => {
  try {
    const wr = await fetch(`${WORKER_HTTP}/gaze`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(req.body || {}),
    });
    res.json(await wr.json());
  } catch (err) {
    res.status(502).json({ error: err.message });
  }
});

app.post('/api/interrupt', async (req, res) => {
  try {
    const { sessionId = '' } = req.body || {};
    if (sendToSession(sessionId, { type: 'interrupt' })) {
      res.json({ ok: true, scoped: true });
      return;
    }
    const wr = await fetch(`${WORKER_HTTP}/interrupt`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ sessionId }),
    });
    res.json(await wr.json());
  } catch (err) {
    res.status(502).json({ error: err.message });
  }
});

function takeNextSpeakableChunk(buffer, { isFirstChunk = false } = {}) {
  const minSentenceChars = isFirstChunk ? 10 : 20;
  // Wait for complete sentences (.!?) so ElevenLabs keeps internal commas intact and renders natural pauses!
  const sentenceRe = new RegExp(`^([\\s\\S]{${minSentenceChars},}?[.!?]+)(?:\\s+|$)`);
  const sentenceMatch = buffer.match(sentenceRe);
  if (sentenceMatch) {
    return {
      chunk: sentenceMatch[1].trim(),
      rest: buffer.slice(sentenceMatch[0].length),
    };
  }
  // Only split on a comma/semicolon as a safety valve for very long run-on sentences (>140 chars)
  if (buffer.length > 140) {
    const longClauseMatch = buffer.match(/^([\s\S]{90,145}?[,;:])(?:\s+|$)/);
    if (longClauseMatch) {
      return {
        chunk: longClauseMatch[1].trim(),
        rest: buffer.slice(longClauseMatch[0].length),
      };
    }
  }
  return null;
}

function buildAnthropicPayload(allMessages, { model, maxTokens, temperature, imageBase64 = '' }) {
  const systemBlocks = [];
  const rawTurns = [];
  for (const m of allMessages) {
    const text = String(m?.content || '').trim();
    if (!text) continue;
    if (m.role === 'system') {
      systemBlocks.push({ text, cacheable: Boolean(m.cacheable) });
    } else if (m.role === 'user' || m.role === 'assistant') {
      rawTurns.push({ role: m.role, content: text });
    }
  }

  // Anthropic Messages API requires alternating user/assistant turns starting with 'user'
  const turns = [];
  for (const t of rawTurns) {
    if (turns.length === 0 && t.role !== 'user') continue;
    if (turns.length > 0 && turns[turns.length - 1].role === t.role) {
      turns[turns.length - 1].content += `\n${t.content}`;
    } else {
      turns.push({ role: t.role, content: t.content });
    }
  }
  if (turns.length === 0) {
    turns.push({ role: 'user', content: 'Olá!' });
  }

  // Attach fresh live webcam snapshot natively to the latest user turn when requested
  if (imageBase64 && turns.length > 0 && turns[turns.length - 1].role === 'user') {
    const lastText = String(turns[turns.length - 1].content || '');
    turns[turns.length - 1] = {
      role: 'user',
      content: [
        {
          type: 'image',
          source: {
            type: 'base64',
            media_type: 'image/jpeg',
            data: imageBase64,
          },
        },
        { type: 'text', text: lastText },
      ],
    };
  }

  // Enable ephemeral prompt caching on static base system blocks (persona + full 23ª SNCT schedule)
  const system = systemBlocks.map((blk, idx) =>
    blk.cacheable || idx === 0
      ? { type: 'text', text: blk.text, cache_control: { type: 'ephemeral' } }
      : { type: 'text', text: blk.text },
  );

  const payload = {
    model,
    max_tokens: maxTokens,
    stream: true,
    system,
    messages: turns,
  };
  // Claude 5.x models reject temperature and think by default unless thinking.type = 'between_tools'
  if (/-(?:5|6)-/.test(String(model || ''))) {
    payload.thinking = { type: 'between_tools' };
  } else if (typeof temperature === 'number') {
    payload.temperature = temperature;
  }
  return payload;
}

async function* streamAnthropicTokens(
  allMessages,
  { model = ANTHROPIC_MODEL, maxTokens = 420, temperature = 0.5, imageBase64 = '', signal } = {},
) {
  const payload = buildAnthropicPayload(allMessages, { model, maxTokens, temperature, imageBase64 });
  const res = await fetch('https://api.anthropic.com/v1/messages', {
    method: 'POST',
    headers: {
      'x-api-key': ANTHROPIC_API_KEY,
      'anthropic-version': '2026-10-21',
      'content-type': 'application/json',
    },
    body: JSON.stringify(payload),
    signal,
  });
  if (!res.ok || !res.body) {
    const errTxt = await res.text().catch(() => '');
    throw new Error(`Anthropic HTTP ${res.status}: ${errTxt.slice(0, 220)}`);
  }

  const reader = res.body.getReader();
  const dec = new TextDecoder();
  let buf = '';
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    const lines = buf.split('\n');
    buf = lines.pop() || '';
    for (const line of lines) {
      if (!line.startsWith('data:')) continue;
      const raw = line.slice(5).trim();
      if (!raw || raw === '[DONE]') continue;
      let parsed;
      try {
        parsed = JSON.parse(raw);
      } catch {
        continue;
      }
      if (parsed.type === 'content_block_delta' && parsed.delta?.type === 'text_delta' && parsed.delta?.text) {
        yield { choices: [{ delta: { content: parsed.delta.text } }] };
      } else if (parsed.type === 'error') {
        throw new Error(parsed.error?.message || 'Anthropic stream error');
      }
    }
  }
}

function detectHeadPolarityReaction(text, gesture = '') {
  if (gesture === 'head_yes' || gesture === 'thumbs_up') return 'head_yes';
  if (gesture === 'head_no' || gesture === 'thumbs_down') return 'head_no';
  if (gesture === 'sadness' || gesture === 'joy' || gesture === 'surprise' || gesture === 'smile') return '';
  const head = String(text || '').slice(0, 120);
  if (/\b(n[aã]o\s+(?:entra|se enquadra|pode|é eleg[ií]vel|basta|atende|substitui|configura)|infelizmente n[aã]o|negativo|discordo)\b/i.test(head) || /^n[aã]o[,!.\s]/i.test(head.trim())) {
    return 'head_no';
  }
  if (/\b(sim[,!.\s]|com certeza|exatamente|claro[,!.\s]|entra sim|pode sim|correto|perfeito|ótimo|concordo)\b/i.test(head)) {
    return 'head_yes';
  }
  return '';
}

app.get('/api/web-search', async (req, res) => {
  const q = String(req.query.q || '').trim();
  if (!q) {
    res.status(400).json({ error: 'Parâmetro q obrigatório.' });
    return;
  }
  try {
    const out = await searchWebSimple(q);
    res.json({ ok: true, query: q, ...out });
  } catch (err) {
    res.status(500).json({ ok: false, error: err.message });
  }
});

app.post('/api/ask', async (req, res) => {
  const startedAt = Date.now();
  const {
    userMessage,
    history = [],
    mode = 'chat',
    avatarId = activeAvatarId,
    audience = 'adult',
    gesture = '',
    visitorName = '',
    visitorGender = '',
    sessionId = '',
    directWs = false,
    quizAction = '',
    quizAnswerKey = '',
    quizQuestionId = '',
    quizPlayerName = '',
    cameraActive = false,
    sceneSummary = '',
    cameraSnapshotBase64 = '',
    resetQuiz = false,
  } = req.body || {};

  res.setHeader('Content-Type', 'text/event-stream; charset=utf-8');
  res.setHeader('Cache-Control', 'no-cache, no-transform');
  res.setHeader('Connection', 'keep-alive');
  res.setHeader('X-Accel-Buffering', 'no');
  res.socket?.setNoDelay?.(true);
  res.flushHeaders?.();

  let aborted = false;
  const sendEvent = (event, data) => {
    if (aborted || res.writableEnded) return;
    try {
      res.write(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
    } catch {
      aborted = true;
    }
  };

  res.on('close', () => {
    if (!res.writableEnded) aborted = true;
  });

  const turnLog = {
    kind: 'turn',
    sessionId: String(sessionId || '').slice(0, 64),
    mode: String(mode || 'chat'),
    audience: audience === 'child' ? 'child' : 'adult',
    gesture: String(gesture || ''),
    avatarId: String(avatarId || activeAvatarId),
    hasVisitorName: Boolean(String(visitorName || '').trim()),
    historyLen: Array.isArray(history) ? history.length : 0,
    userMessage: String(userMessage || '').trim().slice(0, 1200),
    reply: '',
    guiaRefs: [],
    webSearchUsed: false,
    webTitles: [],
    ttsProvider: hasElevenLabsConfigured() ? 'elevenlabs' : 'edge-tts',
    ttsFallbackUsed: false,
    ttsError: '',
    llmModel: hasAnthropicConfigured() ? ANTHROPIC_MODEL : FAST_LLM_MODEL,
    llmFallbackUsed: false,
    queuedChunks: 0,
    ttftMs: null,
    firstAudioMs: null,
    totalMs: null,
    status: 'ok',
    errorMessage: '',
  };

  try {
    const preIntents = mode === 'chat' ? detectConversationIntents(String(userMessage || ''), history) : { isStory: false, isQuiz: false };
    const preMatches =
      mode === 'chat' && userMessage ? retrieveGuiaSections(String(userMessage), history) : [];
    let webResults = [];
    if (mode === 'chat' && shouldUseWebSearch(userMessage, preMatches, { audience, ...preIntents })) {
      const searchOut = await searchWebSimple(String(userMessage)).catch(() => ({ results: [], tookMs: 0 }));
      webResults = searchOut.results || [];
      turnLog.webSearchUsed = true;
      turnLog.webTitles = webResults.slice(0, 4).map((w) => String(w.title || '').slice(0, 100));
    }

    if (resetQuiz && sessionId) {
      const prevQuiz = sessionQuizState.get(String(sessionId).slice(0, 64));
      if (prevQuiz) {
        finalizeQuizRun(prevQuiz, { completed: false });
      }
      sendEvent('quiz', { active: false, stars: 0, round: 0, answered: 0, maxQuestions: QUIZ_MAX_QUESTIONS, ranking: getDailyRankingPayload('', false) });
    }

    const quizState =
      mode === 'chat'
        ? stepInteractiveQuiz(sessionId, {
            userMessage: String(userMessage || ''),
            history,
            quizAction: String(quizAction || ''),
            quizAnswerKey: String(quizAnswerKey || ''),
            quizQuestionId: String(quizQuestionId || ''),
            visitorName: String(visitorName || ''),
            quizPlayerName: String(quizPlayerName || ''),
          })
        : null;

    if (quizState && !quizState.voiceJudge) {
      if (quizState.completed) {
        sendEvent('quiz', {
          active: true,
          finished: true,
          maxQuestions: QUIZ_MAX_QUESTIONS,
          stars: quizState.stars,
          round: quizState.round,
          answered: quizState.answered,
          totalResponseMs: quizState.totalResponseMs,
          totalTimeSec: quizState.totalTimeSec,
          avgResponseSec: quizState.avgResponseSec,
          playerName: quizState.playerName || '',
          lastResult: quizState.lastResult || null,
          ranking: quizState.ranking || getDailyRankingPayload('', false),
        });
      } else if (quizState.exited || quizState.closedForTopic) {
        sendEvent('quiz', {
          active: false,
          stars: quizState.stars,
          round: quizState.round,
          answered: quizState.answered || 0,
          maxQuestions: QUIZ_MAX_QUESTIONS,
          ranking: quizState.ranking || getDailyRankingPayload('', false),
        });
      } else if (quizState.active && quizState.currentQuestion && !quizState.pausedForTopic) {
        const stLive = sessionQuizState.get(String(sessionId || 'global').slice(0, 64));
        if (stLive) stLive.questionShownAtMs = Date.now();
        sendEvent('quiz', {
          active: true,
          finished: false,
          maxQuestions: QUIZ_MAX_QUESTIONS,
          questionId: quizState.currentQuestion.id,
          category: quizState.currentQuestion.category,
          question: quizState.currentQuestion.shortQuestion || quizState.currentQuestion.question,
          options: quizState.currentQuestion.options || [],
          stars: quizState.stars,
          round: quizState.round,
          answered: quizState.answered || 0,
          totalResponseMs: quizState.totalResponseMs || 0,
          totalTimeSec: quizState.totalTimeSec || 0,
          playerName: quizState.playerName || '',
          lastResult: quizState.lastResult || null,
          ranking: quizState.ranking || getDailyRankingPayload('', false),
        });
      }
    } else if (
      !quizState &&
      mode === 'chat' &&
      audience !== 'child' &&
      /\b(simula[çc][aã]o|simulador|meu projeto entra|minha empresa entra|quanto (?:posso |eu )?economiz|c[aá]lculo|calcular (?:o )?(?:benef[ií]cio|incentivo|economia)|eleg[ií]vel na lei do bem)\b/i.test(
        String(userMessage || ''),
      )
    ) {
      sendEvent('simulator', { active: true });
    }

    const { messages, refs, avatar, isStory, isQuiz } = buildSibemMessages({
      mode,
      userMessage,
      history,
      avatarId,
      audience,
      gesture,
      webResults,
      visitorName,
      visitorGender,
      sessionId,
      quizState,
      cameraActive: Boolean(cameraActive),
      sceneSummary: String(sceneSummary || ''),
    });
    turnLog.guiaRefs = refs.map((r) => ({ id: r.id, title: r.title, pages: r.pages }));
    if (refs.length > 0 || webResults.length > 0) {
      sendEvent('knowledge', { refs, webResults });
    }

    // Only route through Node's local WS map if the client is actually proxied through Node.
    // Otherwise (directWs or standalone HTTP test), deliver audioBase64 + reactKind immediately
    // over SSE so we NEVER trigger a slow HTTP round-trip / cold-start to the GPU worker.
    const hasLocalNodeWs = !directWs && sendToSession(sessionId, { type: 'interrupt' });

    const targetMaxTokens =
      mode === 'gesture'
        ? 120
        : mode === 'greet' || mode === 'checkin'
          ? 160
          : isStory
            ? 500
            : isQuiz || quizState?.active
              ? 360
              : 440;
    const targetTemp = mode === 'gesture' ? 0.5 : isStory || isQuiz || audience === 'child' ? 0.6 : 0.38;

    const openNebiusStream = async (model, signal) =>
      openai.chat.completions.create(
        {
          model,
          messages: messages.map(({ role, content }) => ({ role, content })),
          max_tokens: targetMaxTokens,
          temperature: targetTemp,
          chat_template_kwargs: { enable_thinking: false },
          stream: true,
        },
        signal ? { signal } : undefined,
      );

    // Primary: Anthropic Claude Sonnet 4.6 -> Fallback 1: Anthropic Haiku 4.5 -> Fallback 2: Nebius
    async function* streamLlmWithFallback() {
      if (hasAnthropicConfigured()) {
        const anthModels = [ANTHROPIC_MODEL];
        if (ANTHROPIC_FALLBACK_MODEL && ANTHROPIC_FALLBACK_MODEL !== ANTHROPIC_MODEL) {
          anthModels.push(ANTHROPIC_FALLBACK_MODEL);
        }
        for (let mIdx = 0; mIdx < anthModels.length; mIdx += 1) {
          const curModel = anthModels[mIdx];
          const anthCtrl = new AbortController();
          const anthTimer = setTimeout(() => anthCtrl.abort(), LLM_TTFT_FALLBACK_MS);
          let gotFirstToken = false;
          try {
            turnLog.llmModel = curModel;
            if (mIdx > 0) turnLog.llmFallbackUsed = true;
            for await (const part of streamAnthropicTokens(messages, {
              model: curModel,
              maxTokens: targetMaxTokens,
              temperature: targetTemp,
              imageBase64: String(cameraSnapshotBase64 || '').trim(),
              signal: anthCtrl.signal,
            })) {
              if (aborted) return;
              const token = part?.choices?.[0]?.delta?.content || '';
              if (token && !gotFirstToken) {
                gotFirstToken = true;
                clearTimeout(anthTimer);
              }
              yield part;
            }
            clearTimeout(anthTimer);
            if (gotFirstToken) return;
          } catch (err) {
            clearTimeout(anthTimer);
            if (aborted || gotFirstToken) throw err;
            console.warn(`[llm] Anthropic ${curModel} falhou/lento (${err?.message || err}), tentando próximo`);
          }
        }
        turnLog.llmFallbackUsed = true;
      }

      const primaryCtrl = new AbortController();
      const ttftTimer = setTimeout(() => primaryCtrl.abort(), LLM_TTFT_FALLBACK_MS);
      let gotFirstToken = false;
      try {
        turnLog.llmModel = FAST_LLM_MODEL;
        const primaryStream = await openNebiusStream(FAST_LLM_MODEL, primaryCtrl.signal);
        for await (const part of primaryStream) {
          if (aborted) return;
          const token = part?.choices?.[0]?.delta?.content || '';
          if (token && !gotFirstToken) {
            gotFirstToken = true;
            clearTimeout(ttftTimer);
          }
          yield part;
        }
        clearTimeout(ttftTimer);
        if (gotFirstToken) return;
      } catch (err) {
        clearTimeout(ttftTimer);
        if (aborted || gotFirstToken) throw err;
        console.warn(
          `[llm] ${FAST_LLM_MODEL} lento/falhou antes do 1º token (${err?.message || err}), usando ${FALLBACK_LLM_MODEL}`,
        );
      }

      turnLog.llmModel = FALLBACK_LLM_MODEL;
      turnLog.llmFallbackUsed = true;
      const fallbackStream = await openNebiusStream(FALLBACK_LLM_MODEL);
      for await (const part of fallbackStream) {
        if (aborted) return;
        yield part;
      }
    }

    const llmStream = streamLlmWithFallback();

    let fullText = '';
    let pendingSpeak = '';
    let prevSpokenChunk = '';
    let quizVoiceReaction = '';
    let queuedChunks = 0;
    let speakChain = Promise.resolve();
    let firstSpokenSent = false;
    let polarityReacted = false;

    const resolveHeadPolarityReaction = (sampleText) => {
      if (polarityReacted) return '';
      let reactKind =
        quizVoiceReaction ||
        (quizState?.lastResult?.wasCorrect ? 'thumbs_up' : '') ||
        detectHeadPolarityReaction(sampleText, mode === 'gesture' ? gesture : '');
      if (!reactKind && mode === 'greet') reactKind = 'wave';
      if (!reactKind && mode === 'checkin') reactKind = 'welcome';
      if (reactKind) {
        polarityReacted = true;
        if (hasLocalNodeWs) {
          sendToSession(sessionId, { type: 'reaction', kind: reactKind, strength: 1.0, duration: 2.2 });
        }
      }
      return reactKind || '';
    };

    const inferSpeechEmotion = (sampleText) => {
      const txt = String(sampleText || '');
      if (audience === 'child') {
        return /[!?]|uau|incr[ií]vel|rob[oô]|foguete|ci[eê]ncia|super/i.test(txt) ? 'excited' : 'happy';
      }
      if (mode === 'greet') return 'happy';
      if (mode === 'gesture') {
        return ['wave', 'victory', 'thumbs_up'].includes(gesture) ? 'excited' : 'happy';
      }
      if (/glos|reprov|indefer|multa|aten[çc][ãa]o|cuidado|obrigat[óo]ri|prazo final/i.test(txt)) {
        return 'serious';
      }
      if (/[!]|incr[ií]vel|parab[eé]ns|[óo]tim|excelent|maravilh|bem-vind|alegria/i.test(txt)) {
        return 'happy';
      }
      return 'warm';
    };

    const enqueueSpeechChunk = (chunkText) => {
      const cleaned = sanitizeTextForEdgeTts(chunkText);
      if (!cleaned) return;
      queuedChunks += 1;
      turnLog.queuedChunks = queuedChunks;
      const emo = inferSpeechEmotion(cleaned);
      const previousText = prevSpokenChunk;
      prevSpokenChunk = cleaned;
      const ttsPromise = synthesizeSpeechMp3(cleaned, {
        voice: avatar.voice,
        rate: avatar.rate,
        emo,
        audience,
        previousText,
      });
      speakChain = speakChain.then(async () => {
        if (aborted) return;
        const ttsOut = await ttsPromise;
        const mp3 = ttsOut.mp3;
        turnLog.ttsProvider = ttsOut.provider;
        if (ttsOut.fallbackUsed) {
          turnLog.ttsFallbackUsed = true;
          if (ttsOut.ttsError && !turnLog.ttsError) turnLog.ttsError = ttsOut.ttsError;
        }
        if (!mp3.length || aborted) return;
        const audioBase64 = mp3.toString('base64');
        let speakInfo;
        if (hasLocalNodeWs && sendToSession(sessionId, { type: 'speak', audioBase64, emo })) {
          speakInfo = { ok: true, routed: true, via: 'ws', sessionId, emo };
        } else {
          // Fast zero-hop path: send MP3 directly in SSE so browser pushes over its open GPU WS!
          speakInfo = { ok: true, routed: false, via: 'sse', sessionId, emo, audioBase64 };
        }
        if (!firstSpokenSent) {
          firstSpokenSent = true;
          if (turnLog.firstAudioMs === null) turnLog.firstAudioMs = Date.now() - startedAt;
          const reactKind = resolveHeadPolarityReaction(fullText || cleaned);
          if (reactKind && !hasLocalNodeWs) {
            speakInfo = { ...speakInfo, reactKind };
          }
          sendEvent('spoken', speakInfo);
        } else {
          sendEvent('spoken_chunk', speakInfo);
        }
      });
    };

    let awaitingQuizTag = Boolean(quizState?.voiceJudge);
    let tagBuffer = '';

    const applyVoiceQuizDecision = (tag) => {
      if (!quizState?.voiceJudge || !quizState.sessionState) return;
      const st = quizState.sessionState;
      const prevQ = quizState.currentQuestion;
      const nextQ = quizState.candidateNextQuestion;
      if (tag === 'EXIT') {
        if (nextQ) st.usedIds.delete(nextQ.id);
        st.active = false;
        st.currentQuestion = null;
        sendEvent('quiz', { active: false, stars: st.stars, round: st.round });
        return;
      }
      if (tag === 'RETRY') {
        if (nextQ) st.usedIds.delete(nextQ.id);
        sendEvent('quiz', {
          active: true,
          questionId: prevQ.id,
          category: prevQ.category,
          question: prevQ.shortQuestion || prevQ.question,
          options: prevQ.options || [],
          stars: st.stars,
          round: st.round,
          lastResult: null,
        });
        return;
      }
      // CORRECT, WRONG, or SKIP -> advance popup cleanly to nextQ (or finish at 15 questions)!
      let lastResult = null;
      let rankingInfo = getDailyRankingPayload(st.runId, false);
      if (tag === 'CORRECT' || tag === 'WRONG') {
        recordQuizAnswerElapsed(st);
        st.answered += 1;
        const wasCorrect = tag === 'CORRECT';
        if (wasCorrect) {
          st.stars += 1;
          quizVoiceReaction = 'thumbs_up';
        }
        const correctOpt = (prevQ.options || []).find((o) => o.key === prevQ.correctKey);
        lastResult = {
          questionId: prevQ.id,
          wasCorrect,
          correctKey: prevQ.correctKey,
          correctLabel: correctOpt ? `${correctOpt.key}: ${correctOpt.label}` : prevQ.answer,
          funFact: prevQ.funFact,
        };
        if (st.answered >= QUIZ_MAX_QUESTIONS) {
          if (nextQ) st.usedIds.delete(nextQ.id);
          const fin = finalizeQuizRun(st, { completed: true });
          sendEvent('quiz', {
            active: true,
            finished: true,
            maxQuestions: QUIZ_MAX_QUESTIONS,
            stars: fin.finalStars,
            round: fin.finalRound,
            answered: fin.finalAnswered,
            totalResponseMs: fin.finalTotalMs,
            totalTimeSec: fin.totalTimeSec,
            avgResponseSec: fin.avgResponseSec,
            playerName: fin.finalPlayerName,
            lastResult,
            ranking: fin.rankingInfo,
          });
          return;
        }
        if (wasCorrect) {
          if (st.playerName) {
            rankingInfo = upsertDailyQuizScore({
              runId: st.runId,
              name: st.playerName,
              stars: st.stars,
              answered: st.answered,
              totalResponseMs: st.totalResponseMs,
            }).ranking;
          } else {
            const beatLeader = beatsDailyLeader(rankingInfo.leader, st.runId, st.stars, st.totalResponseMs);
            rankingInfo = { ...rankingInfo, isNewRecord: beatLeader };
          }
        }
      }
      if (nextQ) {
        st.currentQuestion = nextQ;
        st.questionShownAtMs = Date.now();
        st.round += 1;
        sendEvent('quiz', {
          active: true,
          finished: false,
          maxQuestions: QUIZ_MAX_QUESTIONS,
          questionId: nextQ.id,
          category: nextQ.category,
          question: nextQ.shortQuestion || nextQ.question,
          options: nextQ.options || [],
          stars: st.stars,
          round: st.round,
          answered: st.answered,
          totalResponseMs: st.totalResponseMs || 0,
          totalTimeSec: Math.round(((st.totalResponseMs || 0) / 1000) * 10) / 10,
          playerName: st.playerName || '',
          lastResult,
          ranking: rankingInfo,
        });
      }
    };

    const emitVisibleToken = (tok) => {
      if (!tok) return;
      fullText += tok;
      pendingSpeak += tok;
      sendEvent('delta', { token: tok, fullText });
      while (true) {
        const next = takeNextSpeakableChunk(pendingSpeak, { isFirstChunk: queuedChunks === 0 });
        if (!next) break;
        pendingSpeak = next.rest;
        enqueueSpeechChunk(next.chunk);
      }
    };

    for await (const part of llmStream) {
      if (aborted) break;
      const token = part?.choices?.[0]?.delta?.content || '';
      if (!token) continue;
      if (turnLog.ttftMs === null) turnLog.ttftMs = Date.now() - startedAt;

      if (awaitingQuizTag) {
        tagBuffer += token;
        const tagMatch = tagBuffer.match(/^\s*\[QUIZ:(CORRECT|WRONG|SKIP|RETRY|EXIT)\]\s*/i);
        if (tagMatch) {
          awaitingQuizTag = false;
          applyVoiceQuizDecision(tagMatch[1].toUpperCase());
          const remainder = tagBuffer.slice(tagMatch[0].length);
          tagBuffer = '';
          emitVisibleToken(remainder);
          continue;
        }
        // If model skipped the leading [QUIZ:...] tag, infer outcome from its opening text so the popup NEVER freezes!
        if ((tagBuffer.trimStart().length > 0 && !tagBuffer.trimStart().startsWith('[')) || tagBuffer.length >= 24) {
          awaitingQuizTag = false;
          const headNorm = normalizePtText(tagBuffer);
          const inferred =
            /\b(acertou|ponto pra|mandou bem|exatamente|correto|certa|isso mesmo|na mosca|ganhou uma estrela)\b/.test(headNorm)
              ? 'CORRECT'
              : /\b(quase|errou|nao foi dessa|a certa e|resposta certa|na verdade)\b/.test(headNorm)
                ? 'WRONG'
                : 'RETRY';
          applyVoiceQuizDecision(inferred);
          const remainder = tagBuffer;
          tagBuffer = '';
          emitVisibleToken(remainder);
        }
        continue;
      }

      emitVisibleToken(token);
    }
    if (awaitingQuizTag && tagBuffer) {
      awaitingQuizTag = false;
      applyVoiceQuizDecision('RETRY');
      emitVisibleToken(tagBuffer);
      tagBuffer = '';
    }

    if (aborted) {
      turnLog.status = 'aborted';
      turnLog.reply = fullText.trim();
      res.end();
      return;
    }

    const finalReply =
      fullText.trim() ||
      'Desculpe, não consegui formular uma resposta agora. Pode repetir sua dúvida sobre a Lei do Bem?';
    turnLog.reply = finalReply;
    sendEvent('reply', { text: finalReply });

    const tail = pendingSpeak.trim();
    if (tail) {
      enqueueSpeechChunk(tail);
    } else if (queuedChunks === 0) {
      enqueueSpeechChunk(finalReply);
    }

    await speakChain;
    sendEvent('done', { text: finalReply });
  } catch (err) {
    console.error('[api/ask]', err);
    turnLog.status = 'error';
    turnLog.errorMessage = String(err?.message || err).slice(0, 500);
    sendEvent('error', { error: err.message || String(err) });
  } finally {
    turnLog.totalMs = Date.now() - startedAt;
    appendInteractionLog(turnLog);
    if (!res.writableEnded) res.end();
  }
});

const server = http.createServer(app);
server.on('connection', (tcpSocket) => {
  tcpSocket.setNoDelay(true);
});
const wss = new WebSocketServer({ noServer: true, perMessageDeflate: false });

server.on('upgrade', (request, socket, head) => {
  const reqUrl = new URL(request.url || '/', `http://${request.headers.host}`);
  if (reqUrl.pathname !== '/ws/avatar') {
    socket.destroy();
    return;
  }

  wss.handleUpgrade(request, socket, head, (clientWs) => {
    const sessionId = reqUrl.searchParams.get('sessionId') || '';
    let upstream = null;
    let closed = false;
    let retryTimer = null;
    let statusTimer = null;
    let clientPingTimer = null;
    let upstreamPingTimer = null;
    let clientAlive = true;
    const pendingToUpstream = [];
    const startedAt = Date.now();

    const sessionHandle = {
      sendJson: (obj) => {
        if (closed) return false;
        const raw = JSON.stringify(obj);
        if (upstream && upstream.readyState === WebSocket.OPEN) {
          upstream.send(raw);
          return true;
        }
        if (pendingToUpstream.length > 24) pendingToUpstream.shift();
        pendingToUpstream.push({ data: raw, isBinary: false });
        return true;
      },
    };
    if (sessionId) {
      activeSessions.set(sessionId, sessionHandle);
    }

    const cleanupTimers = () => {
      if (retryTimer) {
        clearTimeout(retryTimer);
        retryTimer = null;
      }
      if (statusTimer) {
        clearInterval(statusTimer);
        statusTimer = null;
      }
      if (clientPingTimer) {
        clearInterval(clientPingTimer);
        clientPingTimer = null;
      }
      if (upstreamPingTimer) {
        clearInterval(upstreamPingTimer);
        upstreamPingTimer = null;
      }
    };

    const closeBoth = () => {
      if (closed) return;
      closed = true;
      if (sessionId && activeSessions.get(sessionId) === sessionHandle) {
        activeSessions.delete(sessionId);
      }
      cleanupTimers();
      if (clientWs.readyState === WebSocket.OPEN || clientWs.readyState === WebSocket.CONNECTING) {
        try {
          clientWs.close();
        } catch {
          // ignore
        }
      }
      if (upstream && (upstream.readyState === WebSocket.OPEN || upstream.readyState === WebSocket.CONNECTING)) {
        try {
          upstream.close();
        } catch {
          // ignore
        }
      }
    };

    clientWs.on('pong', () => {
      clientAlive = true;
    });

    // Drop dead browser tabs / broken networks quickly so GPU scales down cleanly
    clientPingTimer = setInterval(() => {
      if (closed || clientWs.readyState !== WebSocket.OPEN) return;
      if (!clientAlive) {
        console.log('[ws/avatar] client ping timeout -> closing upstream GPU socket');
        try {
          clientWs.terminate();
        } catch {
          // ignore
        }
        closeBoth();
        return;
      }
      clientAlive = false;
      try {
        clientWs.ping();
      } catch {
        closeBoth();
      }
    }, 10000);

    clientWs.on('message', (data, isBinary) => {
      if (closed) return;
      if (upstream && upstream.readyState === WebSocket.OPEN) {
        upstream.send(data, { binary: isBinary });
      } else {
        if (pendingToUpstream.length > 24) pendingToUpstream.shift();
        pendingToUpstream.push({ data, isBinary });
      }
    });

    clientWs.on('close', closeBoth);
    clientWs.on('error', closeBoth);

    statusTimer = setInterval(() => {
      if (closed || clientWs.readyState !== WebSocket.OPEN || upstream?.readyState === WebSocket.OPEN) return;
      try {
        clientWs.send(
          JSON.stringify({
            type: 'status',
            message: 'Ligando a Sibem... aguarde alguns instantes.',
          }),
        );
      } catch {
        // ignore
      }
    }, 4500);

    const connectUpstream = () => {
      if (closed || clientWs.readyState !== WebSocket.OPEN) return;
      let opened = false;
      const wsUp = new WebSocket(WORKER_WS, { handshakeTimeout: 25000 });
      wsUp.binaryType = 'nodebuffer';
      upstream = wsUp;

      wsUp.on('open', () => {
        if (closed) {
          wsUp.close();
          return;
        }
        opened = true;
        if (statusTimer) {
          clearInterval(statusTimer);
          statusTimer = null;
        }
        while (pendingToUpstream.length > 0) {
          const item = pendingToUpstream.shift();
          wsUp.send(item.data, { binary: item.isBinary });
        }
        upstreamPingTimer = setInterval(() => {
          if (closed || wsUp.readyState !== WebSocket.OPEN) return;
          try {
            wsUp.ping();
          } catch {
            // ignore
          }
        }, 15000);
      });

      wsUp.on('message', (data, isBinary) => {
        if (!closed && clientWs.readyState === WebSocket.OPEN) {
          // Drop stale video frames when network socket backs up so audio/lip-sync never lag behind
          if (isBinary && clientWs.bufferedAmount > 384_000) {
            return;
          }
          clientWs.send(data, { binary: isBinary });
        }
      });

      const handleUpstreamFailure = (reason) => {
        if (closed) return;
        if (upstream === wsUp) upstream = null;
        // During on-demand cold start on Modal GPU (~25-90s), keep retrying until timeout
        if (!opened && Date.now() - startedAt < 150000 && clientWs.readyState === WebSocket.OPEN) {
          retryTimer = setTimeout(connectUpstream, 2500);
          return;
        }
        console.error('[ws/avatar upstream closed]', reason);
        closeBoth();
      };

      wsUp.on('error', (err) => handleUpstreamFailure(err.message));
      wsUp.on('close', () => handleUpstreamFailure('upstream_close'));
    };

    connectUpstream();
  });
});

server.listen(PORT, () => {
  console.log(`[talking-avatar-sibem-gaze] running on http://localhost:${PORT}`);
  refillWarmTtsPool();
});
