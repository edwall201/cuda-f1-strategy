// The simulator in the browser, for the page without a server. The page starts one worker, which answers its questions as
// f1_server would. That one starts a helper for every core, and divides the races among them. Each has a copy of the program and
// memory of its own, because a page may only share memory with its workers if the server that it comes from allows that.
'use strict';

importScripts('f1_web.js', 'gpu.js');  // createSimulator(), made by Emscripten from apps/f1_web.cpp; openGPU()

// The program is compiled once for all of them.
const start = (program, more) => new Promise((resolve, reject) => createSimulator({
  ...more,
  instantiateWasm(imports, done) {
    WebAssembly.instantiate(program, imports).then(instance => done(instance, program), reject);
    return {};
  },
}).then(resolve, reject));

if (self.name === 'helper') help().catch(error => setTimeout(() => { throw error; }));  // which the first worker notices
else answer();

// Runs some races of an order: see src/browser/workers.cpp.
async function help() {
  const program = await new Promise(resolve => { onmessage = ({data}) => resolve(data); }), simulator = await start(program);
  let order = 0;  // where it is in the memory of the program
  onmessage = ({data: {bytes, first, races, size}}) => {
    if (bytes) {
      simulator._free(order);
      order = simulator._malloc(bytes.length);
      simulator.HEAPU8.set(bytes, order);
    }
    const tallies = simulator._run_part(order, first, races), copy = simulator.HEAPU8.slice(tallies, tallies + size);
    postMessage(copy, [copy.buffer]);
  };
  postMessage('ready');
}

// Answers the page, one question after the other.
function answer() {
  const ready = open(), questions = [];
  let simulator, current = null;  // the number of the question that is being answered
  ready.catch(() => {});          // the first question tells
  onmessage = ({data}) => {
    if (data.path) questions.push(data);
    else if (data.id === current) simulator.givenUp = true;  // the page does not wait any more
    else questions.splice(0, Infinity, ...questions.filter(({id}) => id !== data.id));
    if (current === null) next();
  };

  async function next() {
    while (questions.length > 0) {
      const {id, path, parameters} = questions.shift();
      current = id;
      try {
        simulator = await ready;
        simulator.givenUp = false;
        await simulator.load(parameters.race);
        const lines = Object.entries(parameters).map(pair => pair.join('=')).join('\n');
        const status = await simulator.ccall('answer', 'number', ['string', 'string'], [path, lines], {async: true});
        postMessage({id, status, json: simulator.UTF8ToString(simulator._json())});
      } catch (error) {
        postMessage({id, status: 500, json: JSON.stringify({error: `The simulator cannot run here: ${error.message ?? error}`})});
      }
      current = null;
    }
  }
}

async function file(name) {
  const response = await fetch(name);
  if (!response.ok) throw new Error(`${name} is missing (${response.status})`);
  return response;
}

// The program with its helpers, the GPU and the list of the races.
async function open() {
  const [program, list, gpu] = await Promise.all([
    file('f1_web.wasm').then(file => file.arrayBuffer()).then(WebAssembly.compile),
    file('races/list.txt').then(file => file.text()),
    openGPU().catch(() => null)]);
  const helpers = Array.from({length: navigator.hardwareConcurrency || 1}, () => new Worker('worker.js', {name: 'helper'}));
  const started = helpers.map(helper => new Promise((resolve, reject) => {
    helper.onmessage = resolve;
    helper.onerror = ({message}) => reject(new Error(message));
    helper.postMessage(program);
  }));

  // Of every race, the list has the lines that f1_server looks at first. The rest comes once somebody asks about it.
  const simulator = await start(program, {workers: helpers.length, divide, gpu}), here = new Set();
  simulator.FS.mkdir('races');
  for (const race of list.split(/^(?=race )/m)) simulator.FS.writeFile(`races/${race.match(/^race (\S+)/)[1]}.txt`, race);
  simulator._open_races();
  simulator.load = async race => {
    const name = `races/${race}.txt`;
    if (!race || here.has(race) || !simulator.FS.analyzePath(name).exists) return;  // no such race: that will be the answer
    simulator.FS.writeFile(name, await (await file(name)).text());
    here.add(race);
  };
  await Promise.all(started);
  return simulator;

  // A helper that is done gets another part. The parts become smaller, so that all are done at about the same time. If a helper
  // fails, there is no result, but not before the others are done, too: what they say must not get into the next one.
  function divide(bytes, races, size) {
    return new Promise(resolve => {
      const parts = [];
      let left = races, running = 0, failed = false;
      const give = (helper, bytes) => {
        if (left === 0) return running || resolve(failed ? [] : parts);
        const some = Math.min(left, Math.max(16, Math.ceil(left / helpers.length / 2)));
        helper.postMessage({bytes, first: races - left, races: some, size});
        left -= some;
        ++running;
      };
      for (const helper of helpers) {
        helper.onmessage = ({data}) => {
          --running;
          parts.push(data);
          give(helper);
        };
        helper.onerror = () => {  // of which the page hears as well, from the browser
          --running;
          left = 0;
          failed = true;
          give(helper);
        };
        give(helper, bytes);
      }
    });
  }
}
