// For the page without a server. The page asks for /api/… as always, and a worker in the browser answers. This script comes
// before that of the page: see scripts/site.cmake.
'use strict';
if (location.protocol === 'file:') {
  const reason = 'The simulator cannot run here: a browser only starts it from a web server, not from a folder.';
  window.fetch = () => Promise.reject(new Error(reason));
} else {
  const worker = new Worker('worker.js'), waiting = new Map();
  let last = 0;
  worker.onmessage = ({data: {id, status, json}}) => {
    waiting.get(id)?.resolve(new Response(json, {status}));
    waiting.delete(id);
  };
  worker.onerror = ({message}) => {
    for (const {reject} of waiting.values()) reject(new Error(`The simulator cannot run here: ${message}`));
    waiting.clear();
  };
  window.fetch = (address, options = {}) => {
    const {pathname: path, searchParams} = new URL(address, location.href), {signal} = options;
    return new Promise((resolve, reject) => {
      signal?.throwIfAborted();
      const id = ++last;
      waiting.set(id, {resolve, reject});
      signal?.addEventListener('abort', () => {
        if (!waiting.delete(id)) return;
        worker.postMessage({id});  // without a path: nobody waits for this answer any more
        reject(signal.reason);
      });
      worker.postMessage({id, path, parameters: Object.fromEntries(searchParams)});
    });
  };
}
