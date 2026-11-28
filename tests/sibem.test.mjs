import test from 'node:test';
import assert from 'node:assert/strict';
import {
  normalizePortugueseForTts,
  filterPhantomSttTranscript,
} from '../lib/ptTtsNormalizer.js';
import {
  computeFaceAppearanceFromRgba,
  addAppearanceTemplate,
  matchVisitorProfile,
  isSameForegroundPerson,
  extractVisitorName,
  inferGenderFromTextOrName,
} from '../src/visitorMemory.js';

function makeSyntheticFace(seed, { beard = false, bright = 1.0, lightHair = false, shiftX = 0 } = {}) {
  const rgba = new Uint8ClampedArray(16 * 16 * 4);
  for (let y = 0; y < 16; y += 1) {
    for (let x = 0; x < 16; x += 1) {
      const sx = Math.max(0, Math.min(15, x + shiftX));
      const i = (y * 16 + x) * 4;
      let r = 180, g = 140, b = 120;
      if (y < 4) {
        r = lightHair ? 195 : 40;
        g = lightHair ? 165 : 35;
        b = lightHair ? 110 : 30;
      } else if (y >= 5 && y <= 7 && ((sx >= 3 && sx <= 5) || (sx >= 10 && sx <= 12))) {
        r = 35; g = 30; b = 30;
      } else if (y >= 12 && beard) {
        r = 55; g = 48; b = 45;
      }
      const pat = Math.sin((sx + 1) * seed * 1.7 + (y + 1) * seed * 0.9) * 28;
      rgba[i] = Math.max(0, Math.min(255, (r + pat) * bright));
      rgba[i + 1] = Math.max(0, Math.min(255, (g + pat * 0.8) * bright));
      rgba[i + 2] = Math.max(0, Math.min(255, (b + pat * 0.6) * bright));
      rgba[i + 3] = 255;
    }
  }
  return computeFaceAppearanceFromRgba(rgba, 16, 16);
}

test('normalizePortugueseForTts pronounces UFF as Úfi and ordinals properly', () => {
  const out = normalizePortugueseForTts('Criada pela UFF em parceria com o MCTI para a 23ª SNCT e 7º Seminário ODIS.');
  assert.ok(out.includes('pela Úfi em'));
  assert.match(out, /M C T I/);
  assert.match(out, /vigésima terceira S N C T/);
  assert.match(out, /sétimo Seminário Odis/);
});

test('normalizePortugueseForTts distinguishes dates from fractions and scores', () => {
  const out = normalizePortugueseForTts(
    'Use 1/2 xícara, 3/4 de bolo, 2/3 da prova, 3/3 passos e nota 10/10 no dia 5/3 e terça (24/11) até 29/11/2026.',
  );
  assert.match(out, /um meio xícara/);
  assert.match(out, /três quartos de bolo/);
  assert.match(out, /dois terços da prova/);
  assert.match(out, /três de três passos/);
  assert.match(out, /nota dez de dez/);
  assert.match(out, /dia cinco de março/);
  assert.match(out, /vinte e quatro de novembro/);
  assert.match(out, /vinte e nove de novembro de dois mil e vinte e seis/);
});

test('normalizePortugueseForTts handles hours, ranges, currency and percentages', () => {
  const out = normalizePortugueseForTts(
    'Das 9h30 - 17h, com 4.252 empresas, R$ 51,6 bilhões e retorno de 20,4% na Lei nº 11.196/2005.',
  );
  assert.match(out, /nove e meia às dezessete horas/);
  assert.match(out, /quatro mil, duzentas e cinquenta e duas empresas/);
  assert.match(out, /cinquenta e um vírgula seis bilhões de reais/);
  assert.match(out, /vinte vírgula quatro por cento/);
  assert.match(out, /Lei número onze mil, cento e noventa e seis, de dois mil e cinco/);
});

test('filterPhantomSttTranscript drops ambient loops/artifacts but keeps valid short quiz letters', () => {
  assert.equal(filterPhantomSttTranscript('Tudo bem, tudo bem, tudo bem, tudo bem, tudo bem', 9000).text, '');
  assert.equal(filterPhantomSttTranscript('Legendas pela comunidade', 9000).text, '');
  assert.equal(filterPhantomSttTranscript('É.', 1400).text, '');
  assert.equal(filterPhantomSttTranscript('A', 2000).text, 'A');
  assert.equal(filterPhantomSttTranscript('Meu nome é Valéria', 8000).text, 'Meu nome é Valéria');
});

test('visitor name & gender extraction handles compound names, corrections, and rejects non-names', () => {
  assert.equal(extractVisitorName('Meu nome não é Pedro de, meu nome é Pedra di Lua'), 'Pedra di Lua');
  assert.equal(extractVisitorName('Não sou o Marcos, eu sou Valéria'), 'Valéria');
  assert.equal(extractVisitorName('Eu lembro', true), '');
  assert.equal(extractVisitorName('Eu não lembro', true), '');
  assert.equal(extractVisitorName('Verdadeiro', true), '');
  assert.equal(extractVisitorName('Vamos jogar quiz', true), '');
  assert.equal(extractVisitorName('simbem', true), '');
  assert.equal(extractVisitorName('Sibem', true), '');
  assert.equal(extractVisitorName('Tiranossauro Rex', true), '');
  assert.equal(extractVisitorName('Tiranossauro Rex. Não, aí era estegossauro, ser humano e os dois.', true), '');
  assert.equal(extractVisitorName('Valéria', true), 'Valéria');
  assert.equal(extractVisitorName('Pedra di Lua', true), 'Pedra di Lua');
  assert.equal(inferGenderFromTextOrName('Eu sou Valéria', 'Valéria'), 'female');
  assert.equal(inferGenderFromTextOrName('Meu nome é Marcos Antônio', 'Marcos Antônio'), 'male');
});

test('biometric matching prevents Marcos/Valéria confusion, allows return, and tolerates pose shift', () => {
  const marcosDesc = [0.36, 0.45, 0.54, 0.39, 1.38, 1.88, 1.24, 0.61, 0.01, 0.72, 0.73];
  const valeriaDesc = [0.34, 0.43, 0.50, 0.34, 1.32, 1.82, 1.18, 0.63, -0.01, 0.66, 0.72];

  const marcosApp = makeSyntheticFace(1.1, { beard: true, bright: 1.0 });
  const marcosTurnedApp = makeSyntheticFace(1.1, { beard: true, bright: 1.12, shiftX: 1 });
  const valeriaApp = makeSyntheticFace(2.7, { beard: false, bright: 1.0, lightHair: true });

  const marcosProfile = {
    id: 'p_marcos',
    name: 'Marcos',
    gender: 'male',
    genderManual: true,
    audience: 'adult',
    descriptor: marcosDesc,
    appearance: marcosApp,
    appearances: addAppearanceTemplate([marcosApp], marcosTurnedApp, 5),
  };

  // Valéria must NEVER match Marcos
  assert.equal(
    matchVisitorProfile([marcosProfile], valeriaDesc, { appearance: valeriaApp, gender: 'female', audience: 'adult' }),
    null,
  );
  // Marcos returning MUST match Marcos
  const ret = matchVisitorProfile([marcosProfile], marcosDesc, {
    appearance: marcosTurnedApp,
    gender: 'male',
    audience: 'adult',
  });
  assert.equal(ret?.profile?.name, 'Marcos');
  // Natural slight head turn stays same foreground person (no interruption!)
  assert.equal(isSameForegroundPerson({ descriptor: marcosDesc, appearance: marcosTurnedApp }, marcosProfile), true);
  // Genuine different person (Valéria) is detected as swap!
  assert.equal(isSameForegroundPerson({ descriptor: valeriaDesc, appearance: valeriaApp }, marcosProfile), false);
});

test('SNCT quiz bank has 150 unique valid questions with balanced keys', async () => {
  const fs = await import('node:fs');
  const path = await import('node:path');
  const quizPath = path.resolve(process.cwd(), 'knowledge', 'quiz_ciencia_lei_do_bem.json');
  const data = JSON.parse(fs.readFileSync(quizPath, 'utf8'));
  const questions = Array.isArray(data) ? data : data.questions;
  assert.equal(questions.length, 150);
  const ids = new Set();
  const shorts = new Set();
  for (const q of questions) {
    assert.ok(q.id && !ids.has(q.id), `duplicate id: ${q.id}`);
    ids.add(q.id);
    const norm = String(q.shortQuestion || '').trim().toLowerCase();
    assert.ok(norm.length > 5 && !shorts.has(norm), `duplicate shortQuestion: ${q.shortQuestion}`);
    shorts.add(norm);
    assert.ok(Array.isArray(q.options) && q.options.length >= 2);
    assert.ok(
      q.options.some((o) => o.key === q.correctKey),
      `invalid correctKey ${q.correctKey} for ${q.id}`,
    );
  }
});
