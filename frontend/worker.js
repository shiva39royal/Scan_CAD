// Turns the drawing into a real DWG file (AutoCAD 2004 format) inside the browser,
// then reads the DWG back to check every object made it in.
importScripts('dwg-writer.js');
self.onmessage = (e) => {
  try {
    const r = self.dxfToDwg(e.data);
    self.postMessage({ dwg: r.dwg, ok: r.ok, objects: r.objects }, [r.dwg.buffer]);
  } catch (err) {
    self.postMessage({ error: String((err && err.message) || err) });
  }
};
