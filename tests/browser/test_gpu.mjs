// The engines for a browser, in a real one: do cpu_wasm and gpu_web simulate exactly the races of cpu_ref? The programs test_exact
// and test_random find out, in a worker of the browser.
//
//   node tests/browser/test_gpu.mjs build-web [chrome] [--software] [--fast]
//
// --software: on a GPU that is made of software, for a computer without one. --fast: on the faster GPU of a laptop with two.
// See test_page.mjs for the browsers.

import playwright from 'playwright-core';
import { once } from 'node:events';
import { existsSync, readFileSync } from 'node:fs';
import { createServer } from 'node:http';
import path from 'node:path';

const flags = process.argv.slice(2).filter(word => word.startsWith('--')), software = flags.includes('--software');
const [programs = 'build-web', name = process.platform === 'win32' ? 'msedge' : 'chrome'] = process.argv.slice(2).filter(word => !word.startsWith('--'));
const root = path.join(import.meta.dirname, '..', '..');

// Runs a program with the GPU of the browser, and tells what it prints. Its status is lost while it waits for the GPU.
const WORKER = `
importScripts('gpu.js');
onmessage = async ({data: {program, args, software}}) => {
  const say = text => postMessage({text});
  try {
    const gpu = await openGPU({software});
    if (!gpu) throw new Error('this browser has no GPU for a page');
    const since = performance.now();
    while (![20, 22].map(gpu.isReady).every(Boolean)) {
      if (performance.now() - since > 300000) throw new Error('the kernels are not ready after 5 minutes');
      await new Promise(resolve => setTimeout(resolve, 50));
    }
    say(gpu.name + ', with kernels after ' + Math.round(performance.now() - since) + ' ms');
    const reasons = [];
    gpu.giveUp = (giveUp => reason => { reasons.push(reason); giveUp(reason); })(gpu.giveUp);
    importScripts(program);
    let last;
    createSimulator({gpu, arguments: args, print: text => say(last = text), printErr: say, onExit: () => postMessage({last, runs: gpu.runs, reasons})});
  } catch (error) {
    postMessage({runs: 0, reasons: [error.message]});
  }
};`;

const files = createServer(({ url }, response) => {
  const file = url.slice(1), place = file === 'gpu.js' ? path.join(root, 'web', file) : path.join(programs, path.basename(file));
  const type = { '.js': 'text/javascript', '.wasm': 'application/wasm' }[path.extname(file)] ?? 'text/html';
  if (file === 'test.js' || file === '') response.writeHead(200, { 'Content-Type': type }).end(file ? WORKER : '<!doctype html><link rel="icon" href="data:,">');
  else if (existsSync(place)) response.writeHead(200, { 'Content-Type': type }).end(readFileSync(place));
  else response.writeHead(404).end();
}).listen(0, '127.0.0.1');
await once(files, 'listening');

const args = [...(software ? ['--enable-unsafe-webgpu', '--use-webgpu-adapter=swiftshader'] : []), ...(flags.includes('--fast') ? ['--force_high_performance_gpu'] : [])];
const browser = await (['firefox', 'webkit'].includes(name) ? playwright[name].launch() : playwright.chromium.launch({ channel: name, args }));
let failed = 0;
for (const [program, ...rest] of [['here_exact.js', '--quick'], ['here_random.js', software ? '25' : '100']]) {
  const page = await browser.newPage();
  page.on('console', message => { if (!message.text().includes('powerPreference')) console.log(message.text()); });
  await page.goto(`http://127.0.0.1:${files.address().port}/`);
  const { last, runs, reasons } = await page.evaluate(question => new Promise(resolve => {
    const worker = new Worker('test.js');
    worker.onmessage = ({ data }) => data.text === undefined ? resolve(data) : console.log(data.text);
    worker.onerror = ({ message }) => resolve({ runs: 0, reasons: [message] });
    worker.postMessage(question);
  }), { program, args: rest, software });
  // The CPU does the work of a GPU that fails, and is always right.
  const ok = last === 'OK (0 failures)' && runs > 20 && reasons.length === 0;
  console.log(`[${ok ? 'PASS' : 'FAIL'}] ${program}, ${runs} runs on the GPU${reasons.map(reason => `. ${reason}`).join('')}`);
  failed += !ok;
  await page.close();
}
await browser.close();
files.close();
process.exitCode = failed ? 1 : 0;
