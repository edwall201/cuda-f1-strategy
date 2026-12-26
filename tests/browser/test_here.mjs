// The page without a server, in a real browser: does the simulator in the browser say what f1_server says? What the page makes of
// the answers is the same, and tested by test_page.mjs.
//
//   node tests/browser/test_here.mjs build build-web/site [firefox] [--software]
//
// These are the folders of the programs and of the page. See test_page.mjs for the browsers. Without a GPU for the browser,
// gpu_web is left out. --software: Chrome and Edge make one of software, for the parts that are about the GPU. It is slow.

import playwright from 'playwright-core';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { readFileSync } from 'node:fs';
import { createServer } from 'node:http';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const windows = process.platform === 'win32';
const software = process.argv.includes('--software');
const [programs = 'build', site = 'build-web/site', name = windows ? 'msedge' : 'chrome'] = process.argv.slice(2).filter(word => !word.startsWith('--'));
const PATIENCE = 120000;  // ms
const NOW = { race: '2024_spain', lap: 17, neutral: 'as_it_was', wear: 100 }, CAR = { ...NOW, car: 'NOR', compound: 'auto', goal: 'win' };

let passed = 0, failed = 0;
function expect(ok, what, seen = '') {
  console.log(`  [${ok ? 'PASS' : 'FAIL'}] ${what}${ok ? '' : `: ${seen}`}`);
  ok ? ++passed : ++failed;
}

// The files as from any web server, and not at the top of it. In some folders, they are not what they should be.
const gpu = software ? [['worker.js', 'openGPU().catch', 'openGPU({software: true}).catch']] : [];
const CHANGES = {
  'gpu/': gpu,
  'wrong/': [...gpu, ['gpu.js', 'MIN_STINT = 5', 'MIN_STINT = 6']],
  'lost/': [...gpu, ['gpu.js', 'await back.mapAsync', 'if (gpu.runs === 3) device.destroy(); await back.mapAsync']],
  'closed/': [...gpu, ['gpu.js', 'requestAdapter', 'requestNothing']],
  // The helper that begins with 9999 races fails, while the others are at work.
  'helper/': [['worker.js', 'const tallies =', "if (first === 0 && races === Math.ceil(9999 / navigator.hardwareConcurrency / 2)) throw new Error('on purpose');\n    const tallies ="]],
};
const BASE = '/somewhere/else/', types = { '.html': 'text/html', '.js': 'text/javascript', '.wasm': 'application/wasm', '.txt': 'text/plain' };
const loaded = [];
const files = createServer(({ url }, response) => {
  const folder = Object.keys(CHANGES).find(folder => url.startsWith(BASE + folder)) ?? '';
  const file = url.startsWith(BASE) && path.join(site, new URL(url, 'http://files').pathname.slice(BASE.length + folder.length) || 'index.html');
  try {
    let body = readFileSync(file);
    loaded.push(path.basename(file));
    for (const [name, from, to] of CHANGES[folder] ?? []) if (file.endsWith(name)) body = String(body).replace(from, to);
    response.writeHead(200, { 'Content-Type': types[path.extname(file)] }).end(body);
  } catch {
    response.writeHead(404).end();
  }
}).listen(0, '127.0.0.1');
await once(files, 'listening');
const address = `http://127.0.0.1:${files.address().port}${BASE}`;

const probe = createServer().listen(0, '127.0.0.1');  // which port is free?
await once(probe, 'listening');
const { port } = probe.address();
probe.close();
const server = spawn(path.resolve(programs, windows ? 'f1_server.exe' : 'f1_server'), ['--port', port], { stdio: ['ignore', 'pipe', 'inherit'] });
await Promise.race([once(server.stdout, 'data'), once(server, 'exit').then(() => { throw new Error('f1_server has stopped'); })]);
const other = `http://127.0.0.1:${port}`;

const args = software ? ['--enable-unsafe-webgpu', '--use-webgpu-adapter=swiftshader'] : [];
const browser = await (['firefox', 'webkit'].includes(name) ? playwright[name].launch() : playwright.chromium.launch({ channel: name, args }));
const complaints = [], asked = [];  // what the browser says, and the addresses that the pages ask

async function newPage(options) {
  const page = await browser.newPage(options);
  page.setDefaultTimeout(PATIENCE);
  return page;
}

async function open(question = '') {
  const page = await newPage({ viewport: { width: 1280, height: 900 } });
  page.on('console', message => { if (message.type() === 'error') complaints.push(message.text()); });
  page.on('pageerror', error => complaints.push(error.message));
  page.on('request', request => asked.push(request.url()));
  await page.route(address, async route => {  // so that the page is done after a few races
    const answer = await route.fetch(), text = await answer.text();
    await route.fulfill({ response: answer, body: text.replace(/const ((?:MOST|SIDE|DUEL)_RACES) = [^;]+/g, 'const $1 = 512').replace(/const ((?:MOST|DUEL)_MS) = [^;]+/g, 'const $1 = Infinity') });
  });
  await page.goto(`${address}#race=2024_spain&lap=17&car=NOR${question}`);
  return page;
}

async function answersAsTheServerDoes() {
  console.log('The same answers');
  const page = await open();
  const run = { ...CAR, engine: 'cpu_omp', first: 0, races: 100 };
  // The answers with the times left out, and an engine under the name that it has there.
  const ask = async (path, parameters, here) => {
    const its = { ...parameters, ...(parameters.engine && !here && { engine: 'cpu_omp' }) };
    const { status, json } = here ? await page.evaluate(async ([path, parameters]) => {
      const response = await fetch(`${path}?${new URLSearchParams(parameters)}`);
      return { status: response.status, json: await response.json() };
    }, [path, its]) : await fetch(`${other}${path}?${new URLSearchParams(its)}`).then(async response => ({ status: response.status, json: await response.json() }));
    delete json.ms;
    if (Array.isArray(json.laps)) json.laps = json.laps.filter(({ lap }) => lap === 17);  // the server may have a file with every lap
    return `${status} ${JSON.stringify(json)}`;
  };
  const same = async (what, questions, status = 200) => {
    const wrong = [];
    for (const [path, parameters] of questions) {
      const [mine, its] = [await ask(path, parameters, true), await ask(path, parameters, false)];
      if (mine !== its || !mine.startsWith(status)) wrong.push(`${path} ${JSON.stringify(parameters)}: ${mine.slice(0, 200)}, not ${its.slice(0, 200)}`);
    }
    expect(wrong.length === 0, what, wrong[0]);
  };
  await same('the cars, also behind a safety car, on other tyres and after a stop', [{}, { neutral: 'sc' }, { neutral: 'vsc' }, { wear: 150 }, { pitted: 'VER,LEC' }].map(more => ['/api/state', { ...NOW, ...more }]));
  const { engines } = await page.evaluate(() => get('/api/setup')), last = engines.at(-1).name;
  await same('the races, from every engine', engines.map(({ name }) => ['/api/run', { ...run, engine: name }]));
  await same('one race, many, and those from the middle on', [{ races: 1 }, { races: 5000, compound: 'HARD' }, { races: 77, first: 123456789012 }].flatMap(more => ['cpu_wasm', last].map(engine => ['/api/run', { ...run, engine, ...more }])));
  await same('other cars and goals', [{ car: 'VER', goal: 'podium' }, { car: 'SAR', goal: 'auto' }, { car: 'ALB', goal: 'place', neutral: 'sc' }].map(more => ['/api/run', { ...run, engine: 'cpu_wasm', ...more }]));
  await same('where the car comes out', [{}, { neutral: 'sc' }].map(more => ['/api/rejoin', { ...CAR, ...more }]));
  await same('what a stop is worth', [{ stop: 28, tyres: 'HARD' }, { stop: 23, tyres: 'auto', case: 3 }, { stop: 0 }].map(more => ['/api/judge', { ...CAR, ...more }]));
  await same('two cars that answer each other', [{ other: 'auto' }, { other: 'LEC', races: 300 }].map(more => ['/api/duel', { races: 100, ...CAR, ...more }]));
  await same('the laps of a car', [['/api/laps', { race: '2024_spain', car: 'NOR' }]]);
  await same('what is wrong with a question', [['/api/state', { ...NOW, race: 'nothing' }], ['/api/state', { ...NOW, race: '../secret' }], ['/api/state', { ...NOW, lap: 66 }], ['/api/state', { lap: 17 }],
    ['/api/run', { ...run, car: 'XXX' }], ['/api/run', { ...run, races: 0 }], ['/api/judge', { ...CAR, goal: 'auto', stop: 20, tyres: 'auto' }], ['/api/duel', { ...CAR, other: 'NOR', races: 100 }]], 400);
  const [mine, its] = [await ask('/api/setup', {}, true), await ask('/api/setup', {}, false)].map(answer => JSON.parse(answer.slice(4)));
  const races = ({ races }) => races.map(race => JSON.stringify({ ...race, known_laps: race.known_laps.includes(17) })), all = races(its);
  expect(mine.races.length > 0 && races(mine).every(race => all.includes(race)) && mine.engines.map(({ name }) => name).join() === `cpu_ref,cpu_omp,cpu_wasm${mine.gpu && ',gpu_web'}`, 'the races that there are', JSON.stringify(mine));
  expect((await ask('/api/nothing', {}, true)).startsWith('404'), 'and nothing else');
  expect(loaded.filter(file => file === '2024_spain.txt').length === 1, 'a race is loaded once', loaded.join());
  await page.close();
}

async function doesNotWait() {
  console.log('A question that is taken back');
  const page = await open();
  const [reason, after, next] = await page.evaluate(async now => {
    const stop = new AbortController();
    const ask = other => get('/api/duel', {...now, other, races: 65536}, stop.signal).then(() => 'answered', error => error.name);
    const long = ask('VER'), never = ask('LEC');  // which waits for the first one
    await new Promise(resolve => setTimeout(resolve, 1000));
    const since = performance.now();
    stop.abort();
    const reason = `${await long} ${await never} ${await ask('SAI')}`, {cars} = await get('/api/state', now), after = performance.now() - since;
    return [reason, after, `${cars.length} cars and ${(await get('/api/duel', {...now, other: 'LEC', races: 64})).races} races`];
  }, CAR);
  expect(reason === 'AbortError AbortError AbortError' && next === '20 cars and 64 races' && after < 5000, 'does not keep the next one waiting', `${reason}, ${next} after ${after} ms`);
  await page.close();
}

async function usesTheGPU() {
  console.log('The GPU');
  const page = await newPage();
  await page.goto(`${address}gpu/`);
  const [there, used] = await page.evaluate(async software => {
    const adapter = await navigator.gpu?.requestAdapter();
    return [Boolean(adapter && (software || !adapter.info.isFallbackAdapter)), (await get('/api/setup')).gpu];
  }, software);
  expect(there === (used !== ''), `${there ? '' : '(there is none here) '}is used`, used);
  await page.close();
}

const askServer = async (path, parameters) => (await fetch(`${other}${path}?${new URLSearchParams(parameters)}`)).json();

async function doesWithoutTheGPU() {
  console.log('A GPU with a fault');
  const right = (await askServer('/api/run', { ...CAR, first: 0, races: 300, engine: 'cpu_omp' })).checksum;
  for (const [folder, what] of [['wrong/', 'is not used if it gets other races than the CPU'], ['lost/', 'leaves its work to the CPU when it fails']]) {
    const page = await newPage(), said = [];
    page.on('console', message => said.push(message.text()));
    await page.goto(`${address}${folder}`);
    const run = async engine => (await page.evaluate(run => get('/api/run', run), { ...CAR, first: 0, races: 300, engine })).checksum;
    const { gpu } = await page.evaluate(() => get('/api/setup')), checksums = new Set([right, await run('cpu_wasm')]), reason = () => said.find(text => text.startsWith('The GPU is not used any more.'));
    for (const until = Date.now() + PATIENCE; gpu && !reason() && Date.now() < until;) checksums.add(await run('gpu_web'));
    if (gpu) checksums.add(await run('gpu_web'));
    expect(!gpu || (checksums.size === 1 && reason()), `${gpu ? '' : '(there is none here) '}${what}`, `${checksums.size} different answers; ${reason()}`);
    await page.close();
  }
  const page = await newPage();
  await page.goto(`${address}closed/`);
  const { gpu, engines } = await page.evaluate(() => get('/api/setup'));
  expect(gpu === '' && engines.at(-1).name === 'cpu_wasm', 'is as good as none if it cannot be opened', `${gpu} ${engines.at(-1).name}`);
  const duel = { ...CAR, other: 'LEC', races: 100 }, answers = [await page.evaluate(duel => get('/api/duel', duel), duel), await askServer('/api/duel', duel)];
  const [mine, its] = answers.map(({ ms, ...all }) => JSON.stringify(all));
  expect(mine === its, 'and the CPU threads know both cars', `${mine.slice(0, 200)}, not ${its.slice(0, 200)}`);
  await page.close();
}

async function goesOnAfterAFault() {
  console.log('A CPU thread with a fault');
  const page = await newPage(), run = { ...CAR, first: 0 };
  await page.goto(`${address}helper/`);
  const [fault, after] = await page.evaluate(async run => {
    const checksum = async races => (await get('/api/run', { ...run, engine: 'cpu_wasm', races })).checksum;
    return [await checksum(9999).catch(error => error.message), await checksum(300)];
  }, run);
  const { checksum } = await askServer('/api/run', { ...run, engine: 'cpu_omp', races: 300 });
  expect(/on purpose|has failed/.test(fault) && after === checksum, 'gives no answer, and does not spoil the next one', `${fault}; ${after}, not ${checksum}`);
  await page.close();
}

async function showsThePage() {
  console.log('The page');
  const page = await open('&rival=VER');
  await page.waitForFunction(() => shown && finished(shown.total) && theDuel().answer?.races >= DUEL_RACES);
  const { machine, title, problem, gpu, threads, links } = await page.evaluate(() => ({ machine: $('machine').textContent, title: $('verdict').textContent, problem: $('problem').textContent, gpu: setup.gpu, threads: navigator.hardwareConcurrency, links: [...document.links].map(link => link.href).join() }));
  expect(machine === `Running in this browser: ${gpu || 'no GPU'}, ${threads} CPU threads` && title.length > 10 && problem === '', 'is there', `${machine}; ${title}; ${problem}`);
  expect(links === 'https://github.com/edwall201/cuda-f1-strategy', 'it says where the program comes from', links);
  expect(asked.length > 0 && asked.every(url => url.startsWith(address)), 'it asks nobody, but for its own files', asked.filter(url => !url.startsWith(address)).join());
  await page.close();
}

async function mayNotAskOthers() {
  const page = await newPage();
  await page.goto(address);
  const rule = await page.evaluate(other => new Promise(resolve => {
    addEventListener('securitypolicyviolation', event => resolve(event.effectiveDirective));
    setTimeout(resolve, 5000, 'none');
    const request = new XMLHttpRequest();
    request.open('GET', other);
    request.send();
  }), `${other}/api/setup`);
  expect(rule === 'connect-src', 'and the browser would not let it ask others', rule);
  await page.close();
}

async function saysWhatIsMissing() {
  const page = await newPage();
  await page.route('**/f1_web.wasm', route => route.fulfill({ status: 404 }));
  await page.goto(address);
  await page.waitForFunction(() => $('problem').textContent !== '');
  const problem = await page.locator('#problem').textContent();
  expect(problem === 'The simulator cannot run here: f1_web.wasm is missing (404)', 'and it says why if it cannot run', problem);
  await page.goto(pathToFileURL(path.resolve(site, 'index.html')).href);
  await page.waitForFunction(() => $('problem').textContent !== '');
  const folder = await page.locator('#problem').textContent();
  expect(folder.startsWith('The simulator cannot run here: a browser only starts it from a web server'), 'as from a folder', folder);
  await page.close();
}

try {
  await answersAsTheServerDoes();
  await doesNotWait();
  await usesTheGPU();
  await doesWithoutTheGPU();
  await goesOnAfterAFault();
  await showsThePage();
  expect(complaints.length === 0, 'the browser has nothing to complain about', [...new Set(complaints)].join('; '));
  await mayNotAskOthers();
  await saysWhatIsMissing();
} finally {
  await browser.close();
  server.kill();
  files.close();
}
console.log(`\n${passed} passed, ${failed} failed`);
process.exitCode = failed ? 1 : 0;
