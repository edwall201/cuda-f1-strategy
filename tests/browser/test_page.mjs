// The page in a real browser, with the programs that were just built: does it say what f1_strategy says, and does it follow
// the pointer, the keys, the address and a server that goes away?
//
//   npm ci --prefix tests/browser                       once: gets playwright-core, which drives the browser
//   node tests/browser/test_page.mjs build [firefox]    the folder of the programs, and the browser: Edge on Windows
//
// It takes an installed Edge or Chrome (msedge, chrome), or firefox, or webkit, the engine of Safari. These two come from
//
//   node tests/browser/node_modules/playwright-core/cli.js install firefox webkit
//
// It asks only about the race that is in the repository, and the page stops after a few races here, however long they take. So
// it needs no GPU.

import playwright from 'playwright-core';
import { execFileSync, spawn } from 'node:child_process';
import { once } from 'node:events';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:net';
import { tmpdir } from 'node:os';
import path from 'node:path';

const windows = process.platform === 'win32';
const [folder = 'build', name = windows ? 'msedge' : 'chrome'] = process.argv.slice(2), chromium = !['firefox', 'webkit'].includes(name);
const program = name => path.resolve(folder, windows ? `${name}.exe` : name);
const RACES = 4096;  // for each lap of the stop
const wide = process.platform === 'linux';  // its fonts are wider than those of Windows and macOS, so a text may take a line more
const PATIENCE = 120000;  // ms for an answer: a small computer without a GPU needs a quarter of it until the page has nothing left to do

let passed = 0, failed = 0;
function expect(ok, what, seen = '') {
  console.log(`  [${ok ? 'PASS' : 'FAIL'}] ${what}${ok ? '' : `: ${seen}`}`);
  ok ? ++passed : ++failed;
}

// ---------------------------------------------------------------- the server and the browser

async function freePort() {
  const probe = createServer().listen(0, '127.0.0.1');
  await once(probe, 'listening');
  const { port } = probe.address();
  probe.close();
  return port;
}

async function serve(port) {
  const server = spawn(program('f1_server'), ['--port', String(port)], { stdio: ['ignore', 'pipe', 'inherit'] });
  await Promise.race([once(server.stdout, 'data'), once(server, 'exit').then(() => { throw new Error('f1_server has stopped'); })]);
  return server;
}

const browser = await (chromium ? playwright.chromium.launch({ channel: name }) : playwright[name].launch());
const port = await freePort(), server = await serve(port), address = `http://127.0.0.1:${port}/`;
const complaints = [];  // of the browser

// The repository has only one lap of this race. For the whole race, the test makes up what the server says about the others: after
// lap L, Norris wins L of 100 races, or finishes in place 11 - L / 10. And he stopped once more, when a virtual safety car came.
const LAPS = Array.from({ length: 65 }, (_, i) => i + 1);
async function makeUpTheOthers(page) {
  await page.route(url => url.searchParams.has('race'), async route => {
    const url = new URL(route.request().url()), { pathname, searchParams: its } = url, lap = Number(its.get('lap') ?? 17);
    if (pathname === '/api/judge' && !its.has('case') && lap !== 17) {
      const unit = its.get('goal') === 'place' ? 0.1 : 0.01, best = its.get('goal') === 'place' ? lap / 10 - 11 : lap / 100, last = lap === 65;
      const less = its.get('tyres') === 'auto' ? 5 : lap === 22 ? 0.9 : 20;
      return route.fulfill({ json: { plan: last ? [] : [[lap + 3, 'SOFT', 4]], best, same_lap: last ? null : best - 5 * unit, stop: last ? null : best - less * unit } });
    }
    if (its.has('lap')) its.set('lap', 17);
    const answer = await route.fetch({ url: url.href }), json = await answer.json();
    if (pathname === '/api/state') {
      json.lap = lap;
      json.cars.find(car => car.code === 'NOR').raced.stops.splice(1, 0, [30, 'HARD', 1]);
    } else if (pathname === '/api/laps') {
      json.laps = LAPS.map(lap => json.laps.find(known => known.lap === 17 && lap === 17)
        ?? { lap, phase: { 30: 'vsc', 31: 'sc', 32: 'sc' }[lap] ?? 'green', place: 1 + lap % 5, compound: 'HARD', age: lap + 2 });
    }
    await route.fulfill({ response: answer, json });
  });
}

async function newPage(options) {
  const page = await browser.newPage(options);
  page.setDefaultTimeout(PATIENCE);
  return page;
}

async function open(question, { at = address, whole = false, pairs = 256, strict = at === address, ...options } = {}) {
  const page = await newPage({ viewport: { width: 1280, height: 900 }, ...options });
  if (strict) {
    page.on('console', message => { if (message.type() === 'error') complaints.push(message.text()); });
    page.on('pageerror', error => complaints.push(error.message));
  }
  await page.route(at, async route => {
    const answer = await route.fetch(), text = await answer.text();
    const body = text.replace(/const ((?:MOST|SIDE)_RACES) = [^;]+/g, `let $1 = ${RACES}`).replace(/const DUEL_RACES = [^;]+/, `const DUEL_RACES = ${pairs}`).replace(/const ((?:MOST|DUEL)_MS) = [^;]+/g, 'const $1 = Infinity');
    await route.fulfill({ response: answer, body });
  });
  await page.route('**/api/setup*', async route => {  // there may be a file with more laps on this computer
    const answer = await route.fetch(), setup = await answer.json();
    setup.races.find(race => race.name === '2024_spain').known_laps = whole ? LAPS : [17];
    await route.fulfill({ response: answer, json: setup });
  });
  if (whole) await makeUpTheOthers(page);
  // What an element says, with a small letter for tyres that are not new, as f1_strategy prints them, and a dash if none are left.
  await page.addInitScript(() => {
    window.letter = tyre => {
      const letter = tyre.querySelector('text').textContent;
      return Number(tyre.getAttribute('opacity') ?? 1) < 0.5 ? '-' : tyre.querySelector('[stroke-dasharray]') ? letter.toLowerCase() : letter;
    };
    window.reads = element => {
      const copy = element.cloneNode(true);
      for (const tyre of copy.querySelectorAll('.tyre')) tyre.replaceWith(letter(tyre));
      return copy.textContent;
    };
    window.tooWide = '';  // what did not fit into the window for a moment
    const look = () => {
      const { scrollWidth, clientWidth } = document.documentElement ?? {};
      if (scrollWidth > clientWidth) {
        const last = [...document.querySelectorAll('body *')].filter(e => e.getBoundingClientRect().right > clientWidth).at(-1);
        tooWide = `${scrollWidth - clientWidth} px too wide for a moment: ${last?.closest('[id]').id} ${last?.outerHTML.slice(0, 100)}`;
      }
      requestAnimationFrame(look);
    };
    look();
  });
  await page.goto(`${at}#race=2024_spain&lap=17&${question}`);
  return page;
}

const frame = page => page.evaluate(() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done))));

// Until the page shows the full answer to what its controls ask.
async function settled(page) {
  await page.waitForFunction(() => shown && finished(shown.total) && stateKey === JSON.stringify(situation())
    && totalKey === JSON.stringify(shown.question) && shown.question.car === want.car && shown.question.engine === want.engine
    && shown.question.goal === (want.goal ?? 'auto') && shown.question.compound === (want.tyre ?? 'auto')
    && rejoins.key === rejoinsKey(shown.question));
  await frame(page);
  return page;
}

// And until it says whether the advice holds for other tyre wear.
async function judged(page) {
  await settled(page);
  await page.waitForFunction(() => document.querySelectorAll('#wears circle').length > 0 && !document.querySelector('.sure.stale'));
  return page;
}

// And until it knows what other tyres would give, how it ends if the rival answers, and the whole race if the file has it. Then it
// has nothing left to do.
async function atRest(page) {
  await judged(page);
  await page.waitForFunction(() => compounds.every(name => enough(byTyre.sums[name], 4))
    && (document.getElementById('duel').hidden || theDuel().reason || theDuel().answer?.races >= DUEL_RACES)
    && (!hasStory(shown.question) || stories[storyOf(shown.question, shown.total.goal)]?.every(({ best }) => best !== undefined)));
  await frame(page);
  await page.waitForFunction(() => !waiting.size);  // what is out of sight is drawn a moment later
  return page;
}

// The engines come last on the page. They move until everything above them is there, and a click could miss them.
async function takeEngine(page, name) {
  await atRest(page);
  await page.locator(`input[value=${name}]`).check();
}

const text = (page, selector) => page.locator(selector).first().innerText();
const choose = (page, control, words) => page.locator(`#${control} label`, { hasText: words }).click();
// Where something is in the window. Asked in one step, because the page may put a new picture in the place of an old one at any time.
const boxOf = (page, selector) => page.evaluate(selector => document.querySelector(selector).getBoundingClientRect().toJSON(), selector);

// Did the first places on the page stay as they were, and the others only move down?
const keeps = (seen, still) => seen.every((now, i) => i === 0 || now.every((top, k) => k < still ? top === seen[0][k] : top >= seen[i - 1][k]));

// ---------------------------------------------------------------- the parts

const ask = (...options) => execFileSync(program('f1_strategy'), ['--lap', '17', '--races', String(RACES), ...options], { encoding: 'utf8' });

// [the lap, the numbers in the row, the stops, where it comes out] for each lap of the stop: as printed, and as in the table.
const numbers = words => (words.match(/[+−-]?\d+(\.\d+)?/g) ?? []).map(n => Number(n.replace('−', '-')));
const stops = words => (words.match(/\d+ [SMH]\b/gi) ?? []).join();
const printed = answer => answer.split('\n').filter(line => /^(lap|never) /.test(line)).map(line => {
  const [all, places, ahead] = line.match(/ (\d+(?:-\d+)?) +(\w+ \d+%)/) ?? ['', '–', '–'];
  const [lap, win, podium, top10, place, gain, error, gained, gainedError] = numbers(line.replace(all, '').replace(/^never/, 'lap 0'));
  return [lap, [win, podium, top10, place, gain, 2 * error, gained, 2 * gainedError], stops(line), `${places.replace('-', '–')} ${ahead}`];
});
async function table(page) {  // but for the last column, which comes later
  await page.evaluate(() => { document.getElementById('numbers').open = true; });  // while the cards above it come, a click could miss it
  await page.waitForFunction(() => document.querySelector('#tables tr'));
  await frame(page);
  const rows = await page.locator('#tables table').first().locator('tbody tr').evaluateAll(rows => rows.map(row =>
    [...row.cells].map(cell => reads(cell).replace(/\s+/g, ' '))));
  return rows.map(([stop, ...cells]) => {
    const [lap = 0] = numbers(stop), [tyre] = stop.match(/\b[SMH]\b/i) ?? [];
    return [lap, numbers(cells.slice(0, -4).join(' ')), stops(`${lap} ${tyre} ${cells.at(-2)}`), cells.slice(-4, -2).join(' ')];
  });
}

async function saysWhatTheCommandLineSays() {
  console.log('The numbers');
  const sets = [];
  for (const [question, options] of [['car=RUS', '--car RUS'], ['car=HAM&tyre=HARD&track=sc&goal=podium', '--car HAM --tyre HARD --sc --goal podium'],
    ['car=ALO&tyre=SOFT&track=vsc&goal=place', '--car ALO --tyre SOFT --vsc --goal place'], ['car=NOR&track=sc&pitted=PIA-LEC', '--car NOR --sc --pitted LEC,PIA']]) {
    const page = await settled(await open(question)), rows = await table(page), lines = printed(ask(...options.split(' ')));
    const near = (a, b) => Math.abs(a - b) < (Math.abs(b) < 40 && String(a).length > 5 ? 0.011 : 0.016);
    const wrong = lines.filter(([lap, values, its, out], i) => {
      const [itsLap, itsValues, itsStops, itsOut] = rows[i] ?? [];
      return itsLap !== lap || itsStops !== its || itsOut !== out || itsValues.length !== (i ? 8 : 4) || !itsValues.every((v, k) => near(v, values[k]));
    });
    expect(lines.length > 40 && rows.length === lines.length && wrong.length === 0, `as in f1_strategy ${options}`, `${rows.length} rows, ${lines.length} lines; ${JSON.stringify(wrong[0])}`);
    // Above the chart: the tyres, and how many stops follow, for laps in a row.
    const ways = lines.filter(([lap]) => lap).map(([, , its]) => `${its.match(/[SMH]/i)[0]} ${its.split(',').length - 1}`), runs = ways.filter((way, i) => way !== ways[i - 1]);
    const above = await page.locator('#curve svg svg').evaluateAll(marks => marks.map(mark => {
      const words = mark.nextSibling?.nodeName === 'text' ? mark.nextSibling.textContent : '';
      return `${letter(mark)} ${words === '' ? '?' : /to the end/.test(words) ? 0 : parseInt(words.replace(/\D/g, ''))}`;
    }));
    expect(above.length === runs.length && above.every((way, i) => way === runs[i] || way === `${runs[i][0]} ?`), `and above the chart: ${runs.join(', ')}`, above.join());
    sets.push(...lines.map(([, , its]) => its.replace(/\d+ /g, '')));
    await page.close();
  }
  expect([/^[SMH]/, /^[smh]/, /,[SMH]/, /,[smh]/].every(kind => sets.some(its => kind.test(its))), 'with new and used tyres at the next stop and later', [...new Set(sets)].join('; '));

  for (const [question, words] of [['car=NOR&goal=win', /Laps (\d+) to (\d+) are within half a percentage point of the best\.$/],
    ['car=PIA&goal=win', /Up to lap ()(\d+), all are within half a percentage point of the best\.$/]]) {
    const page = await settled(await open(question)), why = await text(page, '#why'), rows = await table(page);
    const best = Math.max(...rows.map(([, [win]]) => win)), good = ([, [win]]) => best - win < 0.5;
    const [from, to] = (why.match(words) ?? []).slice(1).map(lap => Number(lap) || rows[0][0]);
    expect(from < to && rows.filter(([lap]) => lap >= from && lap <= to).every(good) && !rows.filter(([lap]) => lap === from - 1 || lap === to + 1).some(good),
      `the laps that it calls as good are, and no more: ${from} to ${to}`, `${why} ${JSON.stringify(rows.filter(good).map(([lap]) => lap))}`);
    const before = await page.evaluate(() => {  // the same numbers, if there were more to come
      MOST_RACES *= 2;
      const [, why] = conclusion(view());
      MOST_RACES /= 2;
      return why;
    });
    const sentence = why => why.match(words)?.[0];
    expect(sentence(before) === undefined || sentence(before) === sentence(why), 'and no others while the numbers settle', before);
    await page.close();
  }

  const late = await settled(await open('car=VER&goal=win')), said = await late.evaluate(() => {
    const cases = (n, holds, wear, instead) => Array(n).fill({ holds, wear, instead });
    return [[cases(20, true, 100)], [cases(16, true, 100), cases(3, false, 130, 'an earlier stop'), cases(1, false, 60, 'other tyres')],
      [cases(9, true, 100), cases(5, false, 100, 'other tyres'), cases(3, false, 70, 'a later stop'), cases(2, false, 130, 'an earlier stop'), cases(1, false, 60, 'staying out to the end')]]
      .map(all => suretyWords(all.flat()).join(' ').trim());
  });
  expect(said.join(' | ') === 'Holds for any likely tyre wear The advice holds in all 20 equally likely cases. '
    + '| Holds for most of the likely tyre wear The advice holds in 16 of 20 equally likely cases. In 3 with more wear, an earlier stop is clearly better; in 1 with less wear, other tyres. '
    + '| ⚠\ufe0e Depends on the tyre wear The advice holds in 9 of 20 equally likely cases. In 5, other tyres are clearly better; in 6, a later stop, an earlier stop or staying out to the end.',
    'it says for which wear the advice does not hold, and what is better then', said.join(' | '));
  const [verdict, why] = await late.evaluate(() => {
    const {plans, races} = shown.total;  // as if every lap that the stop comes later were worth 0.4 points
    plans.forEach((plan, k) => plan.finish = plan.finish.map((_, p) => p ? 0 : races * (0.3 + 0.004 * k)));
    return conclusion(view());
  });
  expect(verdict === 'Stay out to the end.' && why.endsWith('. A stop from lap 65 on costs less than half a percentage point.'),
    'and it has words for no stop at all', `${verdict} ${why}`);
  await late.close();

  const compared = async (question, options) => {
    const page = await judged(await open(question)), verdict = await text(page, '#verdict'), sure = await text(page, '#sure-text');
    const [, lap, tyres, holds] = ask(...options.split(' ')).match(/stop on lap (\d+) for ([\w ]+)\. It holds in (\d+) of 20/);
    const dots = await page.locator('#wears circle').evaluateAll(dots => dots.filter(dot => dot.getAttribute('fill') === 'var(--chosen)').length);
    expect(verdict === `Stay out until lap ${lap}, then ${tyres}.`, `the same advice as from f1_strategy ${options}`, verdict);
    expect(dots === Number(holds) && sure.includes(`holds in ${holds} of 20`), `which holds for the wear in ${holds} of the 20 cases, too`, `${dots}: ${sure}`);
    return [page, lap, tyres];
  };
  const [places, , tyres] = await compared('car=STR&goal=place', '--car STR --goal place --wear');
  expect(tyres === 'used hards', 'also that these tyres are not new', tyres);
  await places.close();
  const [page, best] = await compared('car=NOR', '--car NOR --wear');
  const instead = await page.evaluate(() => {  // five cases in which one plan wins 60% of the races, and the others half of them
    const {advice, plans: {[advice]: {stops: [[lap, tyres]]}}} = view(), is = (plan, same_lap, stop) => ({plan, best: 0.6, same_lap, stop});
    others.cases = [is([[lap, tyres]], 0.6, 0.6), is([[lap, 'SOFT']], 0.6, 0.5), is([[lap - 3, tyres]], 0.5, 0.5), is([[lap + 3, tyres]], 0.5, 0.5), is([], 0.5, 0.5)];
    return surety(view()).map(c => c.holds ? 'nothing' : c.instead).sort().join(', ');
  });
  expect(instead === 'a later stop, an earlier stop, nothing, other tyres, staying out to the end', 'and it knows what is better in the others', instead);

  const asked = [];
  page.on('request', request => { if (request.url().includes('/api/judge')) asked.push(Object.fromEntries(new URL(request.url()).searchParams)); });
  await page.locator('#wear').fill('60');
  await judged(page);
  const [stop, question] = await page.evaluate(() => [view().plans[view().advice].stops[0], {...shown.question, goal: shown.total.goal, wear: '100', engine: undefined}]);
  const last = asked.slice(-20), wanted = i => JSON.stringify({...question, lap: '17', case: String(i + 1), stop: String(stop[0]), tyres: stop[1]});
  expect(String(stop[0]) !== best && last.length === 20 && last.every((one, i) => JSON.stringify(one) === wanted(i)),
    'it asks once for each case what the stop of the new advice is worth', `${stop}: ${JSON.stringify(last[0])}, not ${wanted(0)}`);
  await page.locator('#car').selectOption('VER');
  await page.locator('#wear').fill('40');
  await judged(page);
  expect(await text(page, '#verdict') === 'Stay out to the end.' && asked.slice(-20).every(({ car, stop, tyres }) => car === 'VER' && stop === '0' && !tyres),
    'or what it is worth not to stop', `${await text(page, '#verdict')} ${JSON.stringify(asked.at(-1))}`);
  await page.close();
}

async function showsWhatIsLeft() {
  console.log('The sets of tyres that are left');
  const left = async page => await page.waitForFunction(() => !waiting.size) && page.evaluate(() => {
    const row = [...document.querySelectorAll('#order-rows tr')].find(row => row.classList.contains('is-chosen')).querySelector('.sets');
    return [[...document.querySelectorAll('#tyre label')].slice(1).map(label => label.title), [...row.children].map(tyre => tyre.getAttribute('aria-label')),
      reads(row), [...document.querySelectorAll('#tyre .tyre')].map(letter).join('')];
  });
  const page = await settled(await open('car=NOR')), [titles, words, row, controls] = await left(page);
  const [, printed] = ask('--car', 'NOR').match(/sets that it has left: (.+)/), best = titles.map(title => title.replace(/s left: ([^,]+).*/, ' $1')).join();
  expect(best.toUpperCase() === printed.replace(/, /g, ',').toUpperCase() && String(words) === String(titles), 'as in f1_strategy', `${titles}; ${printed}`);
  expect(row === 'sMH' && controls === row, 'with a broken ring where the best one is not new', `${row} ${controls}`);
  await page.route('**/api/state*', async route => {
    const answer = await route.fetch(), state = await answer.json();
    state.cars.find(car => car.code === 'NOR').sets = [[0], [], [1, 9]];
    await route.fulfill({ response: answer, json: state });
  });
  await page.locator('#wear').fill('105');
  await settled(page);
  const [others, , now] = await left(page);
  expect(others.join('; ') === 'softs left: new; mediums left: none; hards left: 1 lap old, 9 laps old' && now === 'S-h', 'and faded where there is none', `${others.join('; ')} ${now}`);
  await page.close();
}

async function tellsSpecialRules() {
  console.log('Rules of a single race');
  const note = page => text(page, '#curve-note');
  const page = await atRest(await open('car=NOR'));
  const usual = await note(page);
  let rules = { most_laps: 25, least_stops: 2 };
  await page.route('**/api/state*', async route => {
    const answer = await route.fetch(), state = await answer.json();
    state.most_laps = rules.most_laps;
    state.cars.find(car => car.code === 'NOR').least_stops = rules.least_stops;
    await route.fulfill({ response: answer, json: state });
  });
  const told = async wear => {
    await page.locator('#wear').fill(wear);
    await atRest(page);
    return note(page);
  };
  const both = await told('105');
  rules = { most_laps: null, least_stops: 1 };
  const once = await told('110');
  expect(!/No set|still has/.test(usual) && both.includes('No set of tyres may do more than 25 laps in this race. NOR still has to stop at least twice. In the race')
    && once.includes('chart. NOR still has to stop at least once. In the race'), 'below the curve, if there are any', `${usual} / ${both} / ${once}`);

  const words = async () => [await text(page, '#verdict'), await text(page, '#hero-gain'), await note(page), await text(page, '#curve-legend')].join(' / ');
  const many = await words();
  await page.route('**/api/run*', async route => {
    const answer = await route.fetch(), run = await answer.json();
    await route.fulfill({ response: answer, json: { ...run, plans: run.plans.slice(0, 1) } });
  });
  await page.locator('#wear').fill('115');
  await page.waitForFunction(() => shown.question.wear === 115);
  await frame(page);
  await page.waitForFunction(() => !waiting.size);  // the last card is out of sight
  const one = await words();
  expect(/against stopping now \/ Drag .*where NOR stopped/s.test(many) && /^Nothing left to choose\. \/ There is no other plan\. \/ NOR still has to stop/.test(one) && !/where NOR stopped/.test(one)
    && await page.locator('#curve svg path[fill="var(--ink)"]').count() === 0 && await page.locator('#duel').isHidden(), 'with a single lap that is possible, there is nothing to drag or to compare', `${many} // ${one}`);
  await page.unrouteAll({ behavior: 'ignoreErrors' });  // it still asks for something
  await page.close();

  const place = mkdtempSync(path.join(tmpdir(), 'f1-')), file = path.join(place, 'rules.txt');
  const spain = readFileSync(new URL('../../races/2024_spain.txt', import.meta.url), 'utf8');
  writeFileSync(file, spain.replace(/^lap 17$/m, 'most_laps 25\nlap 17').replace(/^car NOR .*$/m, '$&\nleast_stops NOR 2'));
  const said = /\nNo set of tyres may do more than 25 laps in this race\.\r?\nNOR still has to stop at least twice\.\r?\n/, rows = printed(ask('--race', file, '--car', 'NOR'));
  expect([[], ['--whole-race']].every(more => said.test(ask('--race', file, '--car', 'NOR', ...more)) && !/No set|still has/.test(ask('--car', 'NOR', ...more)))
    && rows.length > 1 && rows.every(([lap, , stops]) => lap && stops.split(',').length > 1), 'f1_strategy says it, too, and has only plans that are allowed', JSON.stringify(rows));
  rmSync(place, { recursive: true });
}

async function asksWhatIfACarHadPitted() {
  console.log('What if a car had just pitted');
  const page = await judged(await open('car=NOR')), tyres = code => page.locator(`button[data-of="tyres of ${code}"]`), press = async (key = 'Enter') => {
    await page.keyboard.press(key);
    await judged(page);
    await page.waitForFunction(() => !waiting.size);
  };
  const note = () => page.locator('#pitted').textContent();  // Safari draws nothing that is out of sight, and then it has no inner text
  const now = async () => ({ why: await text(page, '#why'), note: await note(), in: await page.locator('#order-rows [aria-pressed=true]').evaluateAll(all => all.map(one => one.dataset.of)),
    order: await page.locator('#order-rows .pick:not(.tyres)').allTextContents(), lec: await page.locator('#order-rows tr', { has: tyres('LEC') }).evaluate(row => reads(row.cells[3]).trim()) });
  const first = await now();
  await tyres('LEC').focus();
  await press();
  const one = await now();
  expect(one.why.startsWith('As if LEC had just pitted: NOR wins ') && one.note.startsWith('As if LEC had just pitted.') && first.note === 'Click on the tyres of a car: what if it had just pitted?' && !first.why.startsWith('As if'),
    'the answer says that it is for that', JSON.stringify(one));
  expect(first.order[1] === 'LEC' && first.lec === 'S 17' && one.order.indexOf('LEC') > 4 && one.lec === 'M 0' && String(one.in) === 'tyres of LEC', 'the car falls back in the running order, on new tyres', JSON.stringify([first, one]));
  await page.waitForFunction(() => location.hash.includes('pitted=LEC'));
  await press();
  expect(JSON.stringify(await now()) === JSON.stringify(first), 'the same button, which has moved with the car, takes it back', JSON.stringify(await now()));
  await tyres('PIA').click();
  await tyres('LEC').click();
  await judged(page);
  const said = ask('--car', 'NOR', '--pitted', 'LEC,PIA', '--wear'), [, holds] = said.match(/It holds in (\d+) of 20/), sure = await text(page, '#sure-text');
  expect((await text(page, '#why')).startsWith('As if LEC and PIA had just pitted: ') && said.includes('As if LEC,PIA had just pitted.') && sure.includes(`holds in ${holds} of 20`), 'two cars, and for which wear the advice holds then', `${sure} / ${said}`);
  await page.getByRole('button', { name: 'As it was', exact: true }).click();
  await judged(page);
  await page.waitForFunction(() => !location.hash.includes('pitted') && !waiting.size);
  expect(JSON.stringify(await now()) === JSON.stringify(first), 'and as it was', JSON.stringify(await now()));

  await tyres('LEC').click();
  await page.waitForFunction(() => location.hash.includes('pitted'));
  await page.locator('#race').dispatchEvent('change');  // as if another one were chosen, but there may be only one
  await page.waitForFunction(() => !location.hash.includes('pitted'));
  await judged(page);
  expect(JSON.stringify(await now()) === JSON.stringify(first), 'the next race starts as it was, too', JSON.stringify(await now()));

  await tyres('PIA').click();
  await tyres('LEC').click();
  await page.route('**/api/state*', async route => {
    const answer = await route.fetch(), state = await answer.json();
    state.cars = state.cars.map(car => car.code === 'LEC' ? { code: 'LEC', out: true } : car);
    await route.fulfill({ response: answer, json: state });
  });
  const told = async (wear, some) => {
    await page.locator('#wear').fill(wear);
    await page.waitForFunction(([wear, some]) => shown.question.wear === +wear && shown.question.pitted === some, [wear, some]);
    await frame(page);
    return [await text(page, '#why'), await note()];
  };
  const other = await told('105', 'LEC,PIA');
  await tyres('PIA').click();
  const none = await told('110', 'LEC');
  expect(other[0].startsWith('As if PIA had just pitted: ') && other[1].startsWith('As if PIA had just pitted.') && none[0].startsWith('NOR wins') && none[1].startsWith('Click on the tyres'),
    'a car that is out of the race has not pitted', JSON.stringify([other, none]));
  await page.unrouteAll({ behavior: 'ignoreErrors' });
  await page.close();

  // An address from a time when the race file had other cars. The server refuses it once.
  const old = await settled(await open('car=NOR&pitted=LEC-XYZ', { strict: false }));
  expect(await old.locator('#problem').isHidden() && (await text(old, '#why')).startsWith('NOR wins'), 'a car that is not in the race is forgotten', await text(old, '#why'));
  await old.close();
}

async function movesTheStop() {
  console.log('The lap of the stop');
  const page = await atRest(await open('car=NOR'));
  let asked = 0;
  page.on('request', () => ++asked);
  const plot = await boxOf(page, '#curve > svg'), titles = new Set(), values = new Set();
  await page.mouse.move(plot.x + 150, plot.y + 120);
  await page.mouse.down();
  for (let x = 150; x <= 600; x += 30) {
    await page.mouse.move(plot.x + x, plot.y + 120);
    await frame(page);
    titles.add(await text(page, '#choice-title'));
    values.add(await text(page, '#hero'));
  }
  await page.mouse.up();
  expect(titles.size === 16 && values.size > 12, 'the lap and its chance follow the pointer', `${titles.size} laps, ${values.size} values`);
  await page.mouse.click(plot.x + await page.evaluate(() => curve.x(40)), plot.y + 120);
  await frame(page);
  expect(await text(page, '#choice-title') === 'Stop on lap 40', 'a click chooses the lap under it', await text(page, '#choice-title'));
  expect(asked === 0, 'without a word from the server', `${asked} requests`);
  await page.locator('#stop').focus();
  await page.keyboard.press('Home');
  await frame(page);
  const first = await text(page, '#hero-gain');
  await page.keyboard.press('ArrowRight');
  await frame(page);
  expect(await text(page, '#choice-title') === 'Stop on lap 19', 'the arrow keys move it by a lap', await text(page, '#choice-title'));
  expect(first === 'The other laps are compared with this one.' && /percentage points against stopping now$/.test(await text(page, '#hero-gain')),
    'what it gains against the first one', `${first} / ${await text(page, '#hero-gain')}`);
  await page.keyboard.press('End');
  await frame(page);
  expect(await text(page, '#choice-title') === 'Stop on lap 65', 'as far as the last lap but one', await text(page, '#choice-title'));
  await page.close();
}

async function saysWhereItComesOut() {
  console.log('Where the car comes out');
  const page = await open('car=HAM&tyre=HARD&stop=18'), asked = [];
  page.on('request', request => { if (request.url().includes('/api/rejoin')) asked.push(request.url()); });
  await settled(page);
  const rows = await table(page), wrong = [], tops = [];
  await page.locator('#stop').focus();
  for (const [lap, , , out] of rows) {
    const said = await page.locator('#choice-rejoin').evaluate(line => line.textContent);
    const [places, ahead, share] = out.split(' '), nth = n => n + (['th', 'st', 'nd', 'rd'][n] ?? 'th');
    const words = places === '–' ? '\u00a0' : `comes out ${places.split('–').map(nth).join(' to ')}`
      + (parseInt(share) < 25 ? '' : `, ${parseInt(share) < 50 ? 'often' : 'mostly'} behind ${ahead}`);
    if (said !== words) wrong.push(`${lap}: ${said}, not ${words}`);
    tops.push(await page.evaluate(() => ['hero', 'tiles'].map(id => document.getElementById(id).getBoundingClientRect().top + scrollY)));
    await page.keyboard.press('ArrowRight');
    await frame(page);
  }
  expect(rows.length === 49 && rows.at(-1)[0] === 0 && wrong.length === 0, 'the line follows the lap of the stop, and is as in the table', wrong.slice(0, 3).join('; '));
  expect(keeps(tops, wide ? 1 : 2), 'without a stop, too, what is below keeps its place', tops.join('; '));
  const words = await page.evaluate(() => [[1, 1, '', 93], [1, 3, '', 40], [2, 2, 'VER', 50], [11, 13, 'ALO', 24]].map(([first, last, ahead, percent]) =>
    rejoinWords({first, last, ahead, percent})));
  expect(words.join('; ') === 'comes out 1st, mostly in front; comes out 1st to 3rd, often in front; comes out 2nd, mostly behind VER; comes out 11th to 13th',
    'it has words for a car that leads, and for one that could be behind anybody', words.join('; '));

  await page.keyboard.press('Home');
  await atRest(page);
  asked.length = 0;
  await takeEngine(page, 'cpu_omp');
  await settled(page);
  const forWins = asked.length;
  await choose(page, 'goal', 'Podium');
  await settled(page);
  expect(forWins === 0 && asked.length === 1 && asked[0].includes('goal=podium'), 'it does not depend on the engine, but on what counts', asked.join());
  asked.length = 0;
  let release;
  const held = new Promise(done => { release = done; });
  await page.route('**/api/rejoin*', async route => {
    await held;
    await route.continue();
  });
  await choose(page, 'tyre', 'Soft');
  await page.waitForFunction(() => shown.question.compound === 'SOFT');
  await frame(page);
  expect(await page.locator('#choice-rejoin.stale').count() === 1, 'while it is not known for other tyres, the old line is pale');
  release();
  await settled(page);
  expect(await page.locator('#choice-rejoin.stale').count() === 0 && asked.length === 1, 'until the new one is there', asked.join());

  const kinds = [];  // the questions on the side go to the fastest engine
  page.on('request', request => kinds.push(request.url().includes('/api/rejoin') ? 'rejoin' : request.url().includes('engine=cpu_omp') ? 'answer' : 'side'));
  await page.evaluate(() => { performance.now = () => changedAt; });  // as if the controls had just moved
  await choose(page, 'tyre', 'Best');
  await settled(page);
  expect(kinds.indexOf('rejoin') > kinds.lastIndexOf('answer') && kinds.includes('answer'), 'while the controls move, the answer comes first', kinds.join());
  await page.close();
}

async function comparesTheTyres() {
  console.log('Other tyres');
  const last = page => page.locator('#tables table').first().locator('tbody tr').evaluateAll(rows => rows.map(row => {
    const [first, last] = [row.cells[0], row.cells[row.cells.length - 1]].map(reads);
    return [Number(first.match(/\d+/)?.[0] ?? 0), first.match(/ ([SMH])\b/i)?.[1], last];
  }));
  const line = page => page.locator('#choice-tyres').evaluate(line => reads(line));
  for (const [question, options, column, sign] of [['car=NOR&goal=win', '--car NOR --goal win', 0, 1], ['car=LEC&track=sc&goal=place', '--car LEC --sc --goal place', 3, -1]]) {
    const page = await atRest(await open(question));
    await table(page);
    const values = answer => Object.fromEntries(printed(answer).map(([lap, values]) => [lap, values[column]]));
    const answer = ask(...options.split(' ')), best = values(answer), of = Object.fromEntries(['SOFT', 'MEDIUM', 'HARD'].map(tyre =>
      [answer.includes(`${tyre} new`) ? tyre[0] : tyre[0].toLowerCase(), values(ask(...options.split(' '), '--races', String(4 * RACES), '--tyre', tyre))]));
    const digits = column === 3 ? 2 : 1, wrong = [];
    let missing = 0;
    for (const [lap, own, words] of await last(page)) {
      const said = [...words.matchAll(/([SMH]) ([\d.]+)/gi)].map(([, tyre, value]) => [tyre, Number(value)]);
      const others = lap ? Object.keys(of).filter(tyre => tyre !== own && of[tyre][lap] !== undefined) : [];
      if (lap && others.length < 2) ++missing;
      const right = said.length === others.length && said.every(([tyre, value], i) => others.includes(tyre) && (i === 0 || sign * value <= sign * said[i - 1][1])
        && Math.abs(value - Math.max(best[lap] + of[tyre][lap] - of[own][lap], column === 3 ? 1 : 0)) < 0.5 * 0.1 ** digits + 0.016);
      if (!right) wrong.push(`${lap} ${own}: ${words}, not ${others.map(tyre => `${tyre} ${best[lap] + of[tyre][lap] - of[own][lap]}`)}`);
    }
    expect(Object.keys(best).length > 40 && missing > 0 && wrong.length === 0, `as in f1_strategy ${options} with each of the tyres: ${Object.keys(of).join('')}`, `${missing} laps without some; ${wrong.slice(0, 3).join('; ')}`);
    const chosen = await page.evaluate(() => lapOf(view().plans[view().k])), [, , words] = (await last(page)).find(([lap]) => lap === chosen);
    expect(await line(page) === `other tyres: ${words}`, 'and the line under the number says the same', await line(page));
    await page.close();
  }

  const page = await atRest(await open('car=NOR')), asked = [], before = await line(page);
  page.on('request', request => { if (request.url().includes('/api/run')) asked.push(new URL(request.url()).searchParams); });
  await takeEngine(page, 'cpu_omp');
  await atRest(page);
  expect(asked.length > 0 && asked.every(question => question.get('engine') === 'cpu_omp') && await line(page) === before, 'it does not depend on the engine', `${before}, then ${await line(page)}`);
  let release;
  const held = new Promise(done => { release = done; });
  await page.route(url => url.searchParams.get('compound') === 'SOFT', async route => {  // as if there were no more softs
    await held;
    await route.fulfill({ status: 400, json: { error: 'no softs' } });
  });
  asked.length = 0;
  await page.locator('#wear').fill('150');
  await choose(page, 'track', /^Safety car/);
  await page.waitForFunction(() => shown.question.neutral === 'sc');
  await frame(page);
  expect(await page.locator('#choice-tyres.stale').count() === 1 && await line(page) === before, 'while it is not known, the old line is pale', await line(page));
  release();
  await atRest(page);
  expect(/^other tyres: [MH] [\d.]+%$/i.test(await line(page)) && await page.locator('#problem').isHidden(), 'and tyres that the rules do not allow are left out', await line(page));
  const aside = asked.filter(question => question.get('engine') !== 'cpu_omp' && question.get('neutral') === 'sc');
  expect(new Set(aside.map(question => question.get('compound'))).size === 3 && aside.every(question => question.get('wear') === '150' && question.get('goal') === 'win'),
    'the question is the same but for the tyres', aside.join('; '));
  const keys = await page.evaluate(() => [tyresKey, othersKey, rejoinsKey].map(make => {
    const {goal, ...question} = shown.question, key = (question, goal, stops = [[20, 'HARD']]) => make({...question, goal}, goal, {stops}), now = key(question, goal);
    return [...Object.keys(question).filter(name => key({...question, [name]: 'else'}, goal) !== now), ...(key(question, 'else') !== now ? ['goal'] : []),
      ...([[[21, 'HARD']], [[20, 'SOFT']], []].every(stops => key(question, goal, stops) !== now) ? ['stop'] : [])].join(' ');
  }));
  expect(keys.join('; ') === 'race lap neutral wear car goal; race lap neutral car compound goal stop; race lap neutral wear car compound goal',
    'no answer on the side is kept for another question', keys.join('; '));
  const least = await page.evaluate(() => {  // as if hards had won far more of these races than of all
    const sum = share => ({races: 1000, ms: Infinity, plans: shown.total.plans.map(({stops, finish}) => ({stops, finish: finish.map((_, p) => p ? 0 : 1000 * share)}))});
    byTyre.sums = {SOFT: sum(0), MEDIUM: sum(0.95), HARD: sum(0.9)};
    const v = view(), k = v.plans.findIndex(({stops}) => stops[0]?.[1] === 'HARD');
    return otherTyres(v, k).map(([name, , value]) => `${name} ${fixed(value - (name === 'MEDIUM' ? v.all[k].value : 0), 1)}`).join();
  });
  expect(least === 'MEDIUM 5.0,SOFT 0.0', 'and no chance is less than nothing', least);
  const noted = complaints.findIndex(words => words.includes('status of 400'));  // the browser notes every refusal
  if (noted >= 0) complaints.splice(noted, 1);
  await page.close();
}

async function answersARival() {
  console.log('A rival that does what is best for it');
  const page = await open('car=NOR', { pairs: RACES / 8 }), asked = [];
  page.on('request', request => asked.push(new URL(request.url())));
  await atRest(page);
  const duels = () => asked.filter(({ pathname }) => pathname === '/api/duel').map(({ searchParams }) => [searchParams.get('other'), searchParams.get('races')].join(' '));
  const kinds = asked.map(({ pathname }) => pathname);
  expect(duels().join() === `auto 256,VER ${RACES / 8}` && kinds.lastIndexOf('/api/run') < kinds.lastIndexOf('/api/duel'), 'a few races for each pair of laps first, and more when the answer itself is there', `${duels()}; ${kinds}`);
  const answer = ask('--car', 'NOR', '--against', 'auto'), [, mine, , theirs, , ...chances] = answer.match(/^NOR stops: lap (\d+) (\w), VER: lap (\d+) (\w)\. .* NOR is ([\d.]+)% then, .* VER ([\d.]+)%/m) ?? [];
  const says = async () => [await text(page, '#duel-title'), await text(page, '#duel-verdict'), (await page.locator('#duel-tiles dd').allInnerTexts()).join()].join(' / ');
  const first = await says(), order = Number(mine) < Number(theirs) ? `NOR stops around lap ${mine}, and VER around lap ${theirs}.` : `VER stops around lap ${theirs}, and NOR around lap ${mine}.`;
  expect(chances.length === 2 && first === `If VER knows all this, too / ${order} / ${chances.map(chance => `${chance}%`)}`, 'it ends as in f1_strategy --against', `${first}; ${mine} ${theirs} ${chances}`);
  expect(await page.locator('#rival').inputValue() === 'VER', 'the control shows who the rival is', await page.locator('#rival').inputValue());
  await table(page);
  const tables = await page.locator('#tables table').evaluateAll(tables => tables.slice(-2).map(table => [...table.tBodies[0].rows].map(row => [...row.cells].map(cell => reads(cell).trim()))));
  for (const [rows, said, who, whose] of [[tables[1], answer, 'VER', 'the rival'], [tables[0], ask('--car', 'VER', '--against', 'NOR'), 'NOR', 'the car']]) {
    const lines = said.slice(said.indexOf(`if ${who} stops`)).split('\n').filter(line => /^(lap|never) /.test(line)), wrong = lines.filter((line, i) => {
      const [one = '', other = '', ...its] = rows[i] ?? [], stops = line.match(/lap \d+ \w|never/g).map(stop => stop.replace('lap ', '')), chances = line.match(/[\d.]+(?=%)/g);
      if (who === 'NOR') chances.reverse();  // the program begins with the one that answers, and the page with the car
      return [one, other].some((plan, k) => (plan.match(/^\d+ \w/)?.[0] ?? 'never') !== stops[k]) || chances.some((chance, k) => Math.abs(chance - parseFloat(its[k])) > 0.11);
    });
    expect(lines.length > 40 && rows.length === lines.length && wrong.length === 0, `and the best answer to each lap of ${whose} is the same`, `${rows.length} rows, ${lines.length} lines; ${wrong[0]}`);
  }

  // The picture: the pointer reads it, and a click goes to the lap.
  await page.locator('#duel').scrollIntoViewIfNeeded();
  const astray = await page.evaluate(() => {
    const { answer, own, its, cols, rows } = board, picture = document.querySelector('#duel-plot > svg'), numbers = (element, ...names) => names.map(name => Number(element.getAttribute(name)));
    const cells = [...picture.querySelectorAll('g rect')].map(cell => numbers(cell, 'x', 'y', 'width', 'height')), cellOf = (i, j) => cells[cols.indexOf(i) * rows.length + rows.indexOf(j)];
    const across = (at, [x, , width]) => at > x && at < x + width, down = (at, [, y, , height]) => at > y && at < y + height;
    const [cx, cy] = numbers(picture.querySelector('circle[fill=none]'), 'cx', 'cy'), ending = cellOf(answer.car.ending, answer.other.ending);
    const laps = [...picture.querySelectorAll('text')].filter(label => /^\d+$/.test(label.textContent)).map(label => [Number(label.textContent), label.getAttribute('text-anchor') === 'middle', ...numbers(label, 'x', 'y')]);
    return [...(laps.length < 8 ? ['too few laps'] : []), ...(across(cx, ending) && down(cy, ending) ? [] : ['the ring']),
      ...laps.filter(([lap, isOwn, x, y]) => isOwn ? !across(x, cellOf(own.indexOf(lap), rows[0])) : !down(y - 4, cellOf(cols[0], its.indexOf(lap)))).map(([lap]) => `lap ${lap}`)];
  });
  expect(astray.length === 0, 'the ring and the laps along the picture are where their cells are', astray.join());
  const plot = await boxOf(page, '#duel-plot > svg'), at = (own, its) => page.evaluate(([own, its]) => [board.x(own), board.y(its)], [own, its]);
  const tip = () => page.locator('#tip').evaluate(tip => tip.hidden ? 'nothing' : [...tip.children].map(line => reads(line).replace(/\s+/g, ' ')).join('; '));
  const [x, y] = await at(Number(mine), Number(theirs));
  await page.mouse.move(plot.x + x + 1, plot.y + y - 1);
  const read = await tip();
  expect(read.startsWith(`NOR ${mine} `) && read.includes(` against VER ${theirs} `) && read.endsWith(`; ${chances[0]}%win chance of NOR; ${chances[1]}%win chance of VER`), 'the pointer reads how it ends', read);
  const count = asked.length;
  await page.mouse.click(plot.x + x + 1, plot.y + y - 1);
  await frame(page);
  expect(await text(page, '#choice-title') === `Stop on lap ${mine}` && asked.length === count, 'a click chooses the lap', await text(page, '#choice-title'));
  await page.mouse.move(0, 0);
  await page.locator('#duel-plot').focus();
  await page.keyboard.press('ArrowRight');
  await page.keyboard.press('ArrowUp');
  const next = await tip();
  await page.keyboard.press('Enter');
  await frame(page);
  expect(next.startsWith(`NOR ${Number(mine) + 1} `) && next.includes(` against VER ${Number(theirs) + 1} `) && await text(page, '#choice-title') === `Stop on lap ${Number(mine) + 1}`,
    'the arrow keys and Enter do the same', `${next} ${await text(page, '#choice-title')}`);

  // Another rival. What is there is of the last one until the answer comes.
  let release;
  const held = new Promise(done => { release = done; });
  await page.route('**/api/duel*', async route => {
    await held;
    await route.continue().catch(() => {});
  });
  asked.length = 0;
  const askedBy = action => Promise.all([page.waitForRequest('**/api/duel*'), action]);
  await askedBy(page.locator('#rival').selectOption('LEC'));
  await frame(page);
  await page.mouse.click(plot.x + 200, plot.y + 100);
  await frame(page);
  expect(await page.locator('#duel.stale').count() === 1 && await says() === first && await text(page, '#choice-title') === `Stop on lap ${Number(mine) + 1}` && await tip() === 'nothing',
    'while another rival is on its way, the old picture is pale, and a click does nothing', `${await says()} ${await text(page, '#choice-title')}`);
  release();
  await atRest(page);
  expect(await page.locator('#duel.stale').count() === 0 && (await says()).startsWith('If LEC knows all this, too') && duels().join() === `LEC 256,LEC ${RACES / 8}` && duels().length === asked.length,
    'nothing else is asked again', `${await says()}; ${asked.map(({ pathname }) => pathname)}`);
  await page.waitForFunction(() => location.hash.includes('rival=LEC'));
  await page.reload();
  await atRest(page);
  expect(await page.locator('#rival').inputValue() === 'LEC' && (await says()).startsWith('If LEC knows'), 'the address knows the rival', await says());
  await page.locator('#car').selectOption('LEC');
  await atRest(page);
  expect(!await page.evaluate(() => location.hash.includes('rival')) && !(await page.locator('#rival option').allTextContents()).includes('LEC') && !(await says()).startsWith('If LEC'),
    'another car has a rival of its own', await says());

  // It takes long, and must not keep anybody waiting.
  await page.unroute('**/api/duel*');
  let stuck = 0, dropped = 0;
  page.on('requestfailed', request => { if (request.url().includes('/api/duel')) ++dropped; });
  await page.route('**/api/duel*', () => { ++stuck; });  // never answers
  await askedBy(page.locator('#rival').selectOption('ALB'));
  await askedBy(page.locator('#wear').fill('110'));
  expect(await page.locator('#rival').inputValue() === 'ALB' && await page.locator('#duel.stale').count() === 1, 'the control keeps the rival while the question changes', await page.locator('#rival').inputValue());
  await page.locator('#wear').fill('120');
  await page.waitForFunction(() => shown.question.wear === 120);
  await page.waitForFunction(() => rejoins.key === rejoinsKey(shown.question));
  expect(stuck > 0 && dropped > 0 && await page.locator('#problem').isHidden(), 'the page does not wait for it if something else is asked', `${stuck} ${dropped} ${await text(page, '#problem')}`);
  await page.unroute('**/api/duel*');
  await page.route('**/api/duel*', route => route.fulfill({ status: 400, json: { error: 'VER has nothing to choose' } }));
  await page.locator('#wear').fill('130');
  await atRest(page);
  expect(await says() === 'No duel / VER has nothing to choose. / ' && await page.locator('#duel-plot svg').count() === 0 && await page.locator('#problem').isHidden(), 'or if there is no answer', await says());
  const noted = complaints.findIndex(words => words.includes('status of 400'));  // the browser notes every refusal
  if (noted >= 0) complaints.splice(noted, 1);
  await page.unrouteAll({ behavior: 'ignoreErrors' });
  await page.close();
}

async function tellsTheWholeRace() {
  console.log('The whole race');
  const alone = await atRest(await open('car=NOR'));
  expect(await alone.locator('#story').isHidden(), 'nothing of it if the file has only one lap');
  await alone.close();

  const page = await open('car=NOR&track=sc&wear=80&tyre=HARD', { whole: true }), asked = [];
  page.on('request', request => asked.push(new URL(request.url())));
  await atRest(page);
  const kind = ({ pathname, searchParams }) => pathname === '/api/judge' && !searchParams.has('case') ? 'story' : pathname, kinds = asked.map(kind);
  expect(kinds.indexOf('/api/laps') > Math.max(...['/api/run', '/api/rejoin', '/api/judge', '/api/duel'].map(name => kinds.lastIndexOf(name))), 'it comes after everything else', kinds.join());
  const about = asked.filter(url => kind(url) === 'story').map(({ searchParams }) => Object.fromEntries(searchParams));
  const rest = JSON.stringify({ race: '2024_spain', neutral: 'as_it_was', wear: '100', car: 'NOR', compound: 'auto', goal: 'win' });
  const wrong = about.filter(({ lap, stop, tyres, ...more }) => Number(stop) !== Number(lap) + 1 || tyres !== ({ 22: 'MEDIUM', 29: 'HARD', 46: 'SOFT' }[lap] ?? 'auto') || JSON.stringify(more) !== rest);
  const order = about.map(({ lap }) => lap);
  expect(order.length === 65 && new Set(order).size === 65 && order.slice(0, 3).join() === '22,29,46' && wrong.length === 0,
    'whatever the controls say, one question for each lap of the race as it was, first about the stops that the car made', `${order}; ${JSON.stringify(wrong[0])}`);

  const says = selector => page.locator(selector).evaluate(element => reads(element)), title = await says('#story-title'), legend = await says('#story-legend');
  expect(title === 'The race of NOR as it was' && legend.startsWith('win chance after each lap') && legend.endsWith('virtual safety car'), 'it says what it shows', `${title}; ${legend}`);
  const words = bad => 'Click on a lap to go there. In the race, NOR stopped on lap 23 for M, as good as the best plan; on lap 30 for h, when the virtual safety car came out; '
    + `on lap 47 for s, ${bad} worse than the best plan; and finished 2nd. The simulator judges the stops by what it expected a lap before.`;
  expect(await says('#story-note') === words('20 percentage points'), 'and how good the stops were', await says('#story-note'));
  const one = await page.evaluate(() => reads(html('p', {}, ...storyWords('HAM', 'win', { place: 2, stops: [[18, 'HARD', 0]] }, [{ lap: 17, phase: 'green', best: 0.225, made: 0.214 }]))));
  expect(one.includes(' on lap 18 for H, 1 percentage point worse than the best plan; and finished 2nd.'), 'one point is no points', one);
  const others = await page.evaluate(() => [
    storyWords('HAM', 'win', { place: null, stops: [] }, []),
    storyWords('HAM', 'win', { place: 4, stops: [[18, 'HARD', 0], [30, 'SOFT', 0]] }, [{ lap: 17, phase: 'green', best: 0.009, made: 0 }, { lap: 29, phase: 'sc', best: 0.5, made: null }]),
  ].map(words => reads(html('p', {}, ...words))).join('; '));
  expect(others === 'Click on a lap to go there. In the race, HAM did not stop, and retired.; Click on a lap to go there. In the race, HAM stopped on lap 18 for H; on lap 30 for S; and finished 4th.',
    'but not where it hardly mattered, or if it is not known', others);
  const drawn = () => page.evaluate(() => {
    const [next, best] = [...document.querySelectorAll('#story-plot polyline')].map(line => [...line.points]), y = lap => best[lap - 1].y;
    return [next.length, best.length, y(60) < y(18) && y(18) < y(2), document.querySelectorAll('#story-plot .slow').length, [...document.querySelectorAll('#story-plot svg svg')].map(letter).join('')].join();
  });
  expect(await drawn() === '64,65,true,3,hMhs', 'the lines, the safety car and the tyres are drawn', await drawn());

  const asPrinted = async (car, goal, title) => {  // lap 17 comes from the server
    const printed = ask('--whole-race', '--car', car, '--goal', goal), line = printed.split('\n').find(line => line.startsWith(' 17 '));
    const [stop, ...its] = await page.evaluate(() => (({ best, next, made, plan: [[lap, tyres]] }) => [`${lap} ${tyres[0]}`, best, next, made])(drawnStory.drawn[16]));
    const scores = its.filter(score => score !== null).map(score => goal === 'place' ? -score : 100 * score), places = printed.startsWith(`Spanish Grand Prix 2024, ${car}: its ${title} after each lap`);
    expect(places && line.includes(` ${stop} `) && numbers(line).slice(-scores.length).every((score, i) => Math.abs(score - scores[i]) < (goal === 'place' ? 0.0051 : 0.051)),
      `after lap 17, ${scores.length} numbers of f1_strategy --whole-race`, `${stop} ${its}; ${line}`);
    return scores.length;
  };
  expect(await asPrinted('NOR', 'win', 'chance to win') === 2, 'and it did not stop on lap 18');

  await page.locator('#story').scrollIntoViewIfNeeded();
  const plot = await boxOf(page, '#story-plot > svg'), x = lap => page.evaluate(lap => drawnStory.x(lap), lap), read = async lap => {
    await page.mouse.move(plot.x + await x(lap), plot.y + 120);
    return page.locator('#tip').evaluate(tip => [...tip.children].map(line => reads(line)).join('; '));
  };
  const tips = [await read(46), await read(31), await read(65)];
  expect(tips.join(' | ') === 'NOR after lap 46: 2nd, on H 48 laps old; 46%with the best plan: lap 49 s; 41%with a stop on lap 47; 26%with the stop that it made there'
    + ' | NOR after lap 31: 2nd, on H 33 laps old, safety car; 31%with the best plan: lap 34 s; 26%with a stop on lap 32 | NOR after lap 65: 1st, on H 67 laps old; 65%with the best plan: no stop',
    'the pointer reads a lap', tips.join(' | '));
  asked.length = 0;
  await page.mouse.click(plot.x + await x(40), plot.y + 120);
  await atRest(page);
  const at = await page.evaluate(() => {
    const dot = document.querySelector('#story-plot circle:not(svg svg circle)'), line = [...document.querySelectorAll('#story-plot polyline')].at(-1).points[39];
    return [want.lap, want.goal, Math.hypot(dot.cx.baseVal.value - line.x, dot.cy.baseVal.value - line.y) < 0.1].join();
  });
  expect(at === '40,win,true' && !asked.some(url => ['story', '/api/laps'].includes(kind(url))), 'a click goes to a lap, and the dot with it', `${at}; ${asked.map(kind)}`);

  await choose(page, 'goal', 'Place');
  await atRest(page);
  expect(await says('#story-note') === words('2.0 places') && await drawn() === '64,65,true,3,hMhs', 'for the place, too, better is higher', `${await says('#story-note')} ${await drawn()}`);
  await page.locator('#numbers summary').click();
  await frame(page);
  const rows = await page.locator('#tables table').last().locator('tbody tr').evaluateAll(rows => rows.map(row => [...row.cells].map(cell => reads(cell)).join('|')));
  expect(rows.length === 65 && rows[45] === '46|2|H 48||49 s|6.4|6.9|8.4' && rows[29] === '30|1|H 32|VSC|33 s|8.0|8.5|–' && rows[64] === '65|1|H 67||no stop|4.5|–|–',
    'the table has the same', [rows.length, rows[45], rows[29], rows[64]].join('; '));

  const holdBack = async which => {
    let release;
    const held = new Promise(done => { release = done; });
    await page.route(which, async route => {
      await held;
      await route.fallback();
    });
    return release;
  };
  const tables = () => page.locator('#tables table').count(), all = await tables(), letAll = await holdBack('**/api/laps*');
  const letTheLast = await holdBack(url => kind(url) === 'story' && url.searchParams.get('lap') === '64');  // the page asks for it last
  await page.locator('#car').selectOption('ALB');
  await page.waitForRequest(request => request.url().includes('/api/laps'));
  await page.locator('#story-plot').click({ position: { x: 400, y: 120 } });
  const pale = await page.evaluate(() => [document.querySelectorAll('#story.stale').length, want.lap, document.getElementById('tip').hidden].join());
  expect(pale === '1,40,true' && await says('#story-title') === title, 'while another car is on its way, the old picture is pale, and a click does nothing', `${pale} ${await says('#story-title')}`);
  letAll();
  await page.waitForFunction(() => stories[storyOf(shown.question, shown.total.goal)]?.filter(({ best }) => best === undefined).length === 1);
  await page.evaluate(() => redraw());
  await frame(page);
  const without = await tables();
  letTheLast();
  await atRest(page);
  expect(await page.locator('#story.stale').count() === 0 && await says('#story-title') === 'The race of ALB as it was' && without === all - 1 && await tables() === all,
    'until it is there, and the table when it is complete', `${await says('#story-title')}, ${without} tables, then ${await tables()} of ${all}`);
  expect(await asPrinted('ALB', 'top10', 'chance of the top 10') === 3, 'and it stopped on lap 18');
  asked.length = 0;
  await page.locator('#car').selectOption('NOR');
  await atRest(page);
  expect(await says('#story-title') === title && !asked.some(url => ['story', '/api/laps'].includes(kind(url))), 'and the first one need not be asked for again', asked.map(kind).join());
  const its = await page.evaluate(() => {
    const plot = document.getElementById('story-plot');
    document.getElementById('story').hidden = true;  // as for a race with one lap, while the window gets another size
    widths['story-plot'] = 5000;
    drawStory();
    return [plot.clientWidth, Number(plot.firstChild.getAttribute('width'))];
  });
  expect(its[0] > 500 && its[1] === its[0], 'when it comes back, it is as wide as its card', its.join());
  await page.close();
}

async function answersTheLastQuestion() {
  console.log('The controls');
  const page = await settled(await open('car=NOR'));
  await page.route('**/api/run*', async route => {  // a slow server
    await new Promise(done => setTimeout(done, 100));
    await route.continue().catch(() => {});
  });
  await page.locator('#car').selectOption('HAM');
  await page.locator('#car').selectOption('VER');
  await choose(page, 'track', /^Safety car/);
  await choose(page, 'tyre', 'Soft');
  await choose(page, 'goal', 'Podium');
  await page.unroute('**/api/run*');
  await settled(page);
  const some = rows => rows.map(([lap, [win, podium]]) => [lap, win, podium]);
  const answers = (rows, ...tyre) => {
    const lines = some(printed(ask('--car', 'VER', '--sc', '--goal', 'podium', ...tyre)));
    return rows.length === lines.length && rows.every(([lap, win, podium], i) => lap === lines[i][0] && Math.abs(win - lines[i][1]) < 0.011 && Math.abs(podium - lines[i][2]) < 0.011);
  };
  const softs = some(await table(page)), rows = JSON.stringify(softs);
  expect(answers(softs, '--tyre', 'SOFT'), 'the answer is the one to the last question', rows);
  expect(/^VER is on the podium in /.test(await text(page, '#why')), 'and says so', await text(page, '#why'));

  await page.waitForFunction(() => location.hash.includes('goal=podium'));
  await page.reload();
  await settled(page);
  expect(JSON.stringify(some(await table(page))) === rows, 'the address has the whole question', await page.evaluate(() => location.hash));
  await choose(page, 'tyre', 'Best');
  await settled(page);
  const best = some(await table(page));
  expect(answers(best) && !answers(best, '--tyre', 'SOFT'), 'and the best tyres can be chosen again', JSON.stringify(best));
  await page.close();

  const other = await settled(await open('car=XYZ&tyre=WOOD&track=snow&wear=999&goal=glory&engine=steam&stop=-4').then(async page => {
    await page.waitForFunction(() => !document.getElementById('problem').hidden);
    await page.locator('#car').selectOption('NOR');
    return page;
  }));
  expect(await other.evaluate(() => want.wear === 200 && want.track === 'as_it_was' && want.tyre === null), 'nonsense in the address does no harm',
    await other.evaluate(() => JSON.stringify(want)));
  await other.close();
}

async function keepsStill() {
  const page = await judged(await open('car=NOR&track=sc'));  // with an answer in one line
  const tops = () => page.evaluate(() => ['verdict', 'wears', 'sure-title', 'curve', 'places'].map(id => Math.round(document.getElementById(id).getBoundingClientRect().top + scrollY)));
  const first = [await tops()];
  await choose(page, 'track', /^As it was/);
  await judged(page);
  first.push(await tops());
  for (const [width, still, what] of [[1280, wide ? 2 : 5, 'nothing moves while the answer changes'], [910, 2, 'in a small window, only what is below longer texts'],
    [430, 1, 'on a phone, too']]) {
    await page.setViewportSize({ width, height: 900 });
    const seen = width === 1280 ? [...first] : [];
    for (const wear of [100, 70, 40, 100, 155, 200]) {  // the texts take more and fewer lines
      await page.locator('#wear').fill(String(wear));
      await judged(page);
      seen.push(await tops());
    }
    expect(keeps(seen, still), what, seen.join(' | '));
  }
  await page.locator('#wear').fill('100');
  await page.setViewportSize({ width: 1280, height: 900 });
  await judged(page);
  expect(String(await tops()) === String(first[1]), 'and a wider window gives the room back', `${await tops()}, not ${first[1]}`);
  await page.setViewportSize({ width: 1100, height: 900 });  // here the gain over stopping now takes a second line, but not on the first lap
  await judged(page);
  const seen = [];
  for (const key of ['Home', 'End', 'Home', 'End']) {
    await page.locator('#stop').press(key);
    await frame(page);
    seen.push(await tops());
  }
  expect(keeps(seen, 4), 'nor does what is below the number, while the stop moves', seen.join(' | '));
  await page.close();
}

async function getsTheSameFromEveryEngine() {
  console.log('The engines');
  const page = await settled(await open('car=NOR')), first = JSON.stringify(await table(page));
  const names = await page.locator('input[name=engine]').evaluateAll(all => all.map(input => input.value)), wrong = [];
  for (const name of names) {
    await takeEngine(page, name);
    await settled(page);
    if (JSON.stringify(await table(page)) !== first) wrong.push(name);
  }
  expect(names.length > 1 && wrong.length === 0, 'they fill the same tables', wrong.join());
  await atRest(page);
  await page.locator('#compare').click();
  await page.waitForFunction(() => !document.getElementById('compare').disabled);
  expect((await text(page, '#compare-text')).includes(`All ${names.length} agree`), 'and agree on every race', await text(page, '#compare-text'));
  await page.close();
}

async function saysWhatIsWrong() {
  console.log('When there is no answer');
  const page = await newPage();
  await page.route('**/api/state*', async route => {
    const answer = await route.fetch(), state = await answer.json();
    state.cars.find(car => car.code === 'HAM').out = true;
    await route.fulfill({ response: answer, json: state });
  });
  await page.goto(`${address}#race=2024_spain&lap=17&car=HAM`);
  await page.locator('#problem').waitFor();
  expect((await text(page, '#problem')).startsWith('HAM is no longer in the race'), 'a car that is out', await text(page, '#problem'));
  await page.close();
  const gone = await newPage();
  await gone.goto(`${address}#race=2024_spain&lap=17&car=HAM&tyre=MEDIUM`);
  await gone.locator('#problem').waitFor();
  expect(await text(gone, '#problem') === 'HAM has no mediums left. Choose other tyres.', 'a car without the tyres', await text(gone, '#problem'));
  await gone.close();

  const itsPort = await freePort(), at = `http://127.0.0.1:${itsPort}/`;
  let itsServer = await serve(itsPort);
  const other = await settled(await open('car=NOR', { at }));
  itsServer.kill();
  await once(itsServer, 'exit');
  await other.locator('#car').selectOption('VER');
  await other.locator('#problem').waitFor();
  expect((await text(other, '#problem')).startsWith('The server does not answer'), 'a server that has gone', await text(other, '#problem'));
  itsServer = await serve(itsPort);
  await settled(other);
  expect(await other.locator('#problem').isHidden() && (await text(other, '#why')).includes('VER'), 'it goes on when the server is back', await text(other, '#why'));
  itsServer.kill();
  await other.close();
}

async function canBeUsedWithoutAMouse() {
  console.log('Keys and fingers');
  const page = await atRest(await open('car=NOR', { whole: true })), at = [];
  const tab = name === 'webkit' && process.platform === 'darwin' ? 'Alt+Tab' : 'Tab';  // Tab alone leaves out the sliders there
  await page.locator('#goal input').first().focus();
  for (let i = 0; i < 6; ++i) {
    await page.keyboard.press(tab);
    await frame(page);
    const id = await page.evaluate(() => document.activeElement.id), said = await text(page, '#tip');
    if (id !== 'rival') await page.keyboard.press('ArrowRight');
    await frame(page);
    at.push(id + (await text(page, '#tip') === said ? ' without news' : ''));
  }
  expect(at.join() === 'wears,stop,places,duel-plot,rival without news,story-plot', 'Tab goes from the controls to the charts, and the arrow keys read them', at.join());
  await page.keyboard.press('Enter');
  await atRest(page);
  expect(await text(page, '#lap-text') === '2 of 66', 'and Enter goes to a lap', await text(page, '#lap-text'));
  await page.close();

  if (!chromium) return;  // no other browser lets a test move a finger
  const phone = await judged(await open('car=NOR', { viewport: { width: 390, height: 844 }, hasTouch: true, isMobile: true }));
  await phone.locator('#curve').scrollIntoViewIfNeeded();
  const plot = await boxOf(phone, '#curve'), session = await phone.context().newCDPSession(phone);
  const touch = (type, x, y) => session.send('Input.dispatchTouchEvent', { type, touchPoints: type === 'touchEnd' ? [] : [{ x, y }] });
  const swipe = async (dx, dy) => {
    await touch('touchStart', plot.x + 150, plot.y + 200);
    for (let i = 1; i <= 10; ++i) {
      await touch('touchMove', plot.x + 150 + dx * i / 10, plot.y + 200 + dy * i / 10);
      await frame(phone);
    }
    await touch('touchEnd');
    await frame(phone);
  };
  const now = () => phone.evaluate(() => [curve.laps[curve.v.k], scrollY]);
  await phone.touchscreen.tap(plot.x + 150, plot.y + 200);
  await frame(phone);
  const [lap, top] = await now();
  await swipe(120, 2);
  const [moved, still] = await now();
  expect(moved > lap + 5 && still === top, 'a finger that moves sideways moves the stop', `from lap ${lap} to ${moved}, scrolled by ${still - top}`);
  await swipe(3, -150);
  await phone.waitForTimeout(200);
  const [, scrolled] = await now();
  expect(scrolled > top + 50, 'and one that moves up scrolls the page', `by ${scrolled - top}`);
  await phone.close();
}

async function fitsTheWindow() {
  console.log('The layout');
  for (const [width, colorScheme] of [[1920, 'light'], [1280, 'dark'], [1000, 'light'], [768, 'dark'], [390, 'light']]) {
    const page = await atRest(await open('car=NOR', { whole: true, viewport: { width, height: 900 }, colorScheme }));
    await page.locator('#story').scrollIntoViewIfNeeded();
    const wrong = await page.evaluate(() => {
      const out = [], box = e => e.getBoundingClientRect(), wide = document.documentElement.scrollWidth - document.documentElement.clientWidth;
      if (wide > 0) out.push(`${wide} px too wide`);
      if (tooWide) out.push(tooWide);
      for (const part of document.querySelectorAll('.glass > *')) {
        const [a, plate] = [box(part), box(part.parentNode)];
        if (a.left < plate.left || a.right > plate.right || a.top < plate.top || a.bottom > plate.bottom) out.push(`"${part.textContent}" is not on its glass`);
      }
      const labels = [...document.querySelectorAll('#curve text, #places text, #wears text, #duel-plot text, #story-plot text')];
      for (const label of labels) {
        const [a, card] = [box(label), box(label.closest('.card'))];
        if (a.left < card.left || a.right > card.right) out.push(`"${label.textContent}" is cut off`);
        for (const other of labels.slice(labels.indexOf(label) + 1)) {
          const b = box(other);
          if (a.left < b.right && b.left < a.right && a.top + 4 < b.bottom && b.top + 4 < a.bottom) out.push(`"${label.textContent}" is on "${other.textContent}"`);
        }
      }
      return out;
    });
    expect(wrong.length === 0, `${width} px, ${colorScheme}`, wrong.join('; '));
    await page.close();
  }
  const page = await atRest(await open('car=NOR'));
  const plates = await page.evaluate(() => [...document.querySelectorAll('.glass')].map(plate => getComputedStyle(plate, '::before').backdropFilter));
  expect(plates.length > 0 && plates.every((filter, i) => filter.includes(chromium ? `#lens-${i}` : 'blur')), `every control is ${chromium ? 'a lens' : 'blurred glass'}`, plates.join());
  await choose(page, 'look', 'Tinted');
  await page.reload();
  await settled(page);
  expect(await page.evaluate(() => document.documentElement.dataset.glass) === 'tinted', 'it remembers the kind of glass');
  await page.close();
}

try {
  await saysWhatTheCommandLineSays();
  await showsWhatIsLeft();
  await tellsSpecialRules();
  await asksWhatIfACarHadPitted();
  await movesTheStop();
  await saysWhereItComesOut();
  await comparesTheTyres();
  await answersARival();
  await tellsTheWholeRace();
  await answersTheLastQuestion();
  await keepsStill();
  await getsTheSameFromEveryEngine();
  await saysWhatIsWrong();
  await canBeUsedWithoutAMouse();
  await fitsTheWindow();
  console.log('The browser');
  expect(complaints.length === 0, 'has nothing to complain about', [...new Set(complaints)].join('; '));
} catch (error) {
  for (const page of browser.contexts().flatMap(context => context.pages())) {
    console.log(`\n${page.url()} shows\n${(await page.locator('body').innerText()).slice(0, 1500)}\n`);
  }
  throw error;
} finally {
  await browser.close();
  server.kill();
}
console.log(`\n${passed} passed, ${failed} failed`);
process.exitCode = failed ? 1 : 0;
