// Optional test helper for trusted, local, classic-script web apps. Called
// by the editor under its normal permissions, never by the inference server.
const fs = require('node:fs')
const path = require('node:path')
const assert = require('node:assert/strict')

module.exports = function openPage(jsdomPath, saved = {}, entry = 'index.html') {
  const { JSDOM } = require(jsdomPath)
  const root = fs.realpathSync(process.cwd())
  function read(relative) {
    const file = fs.realpathSync(path.resolve(root, relative))
    const local = path.relative(root, file)
    assert(!path.isAbsolute(local) && !local.startsWith('..' + path.sep), 'outside workspace')
    return fs.readFileSync(file, 'utf8')
  }
  const w = new JSDOM(read(entry), {
    url: 'https://local.invalid/', runScripts: 'outside-only', pretendToBeVisual: true
  }).window
  const d = w.document
  const all = selector => Array.from(d.querySelectorAll(selector))
  const asset = (node, attr) => {
    const src = node.getAttribute(attr)
    assert(src && !/^(?:[a-z]+:|[/\\])/i.test(src), 'expected relative asset')
    return read(path.join(path.dirname(entry), src.split(/[?#]/)[0]))
  }
  try {
    assert(!d.querySelector('style,[style],script:not([src])'), 'inline CSS or script')
    assert(!all('*').some(el => el.getAttributeNames().some(k => /^on/i.test(k))), 'inline handler')
    const styles = all('link[rel~="stylesheet"]')
    const scripts = all('script[src]')
    assert(styles.length && scripts.length, 'missing stylesheet or script')
    for (const link of styles) assert(asset(link, 'href').trim(), 'empty CSS')
    for (const [key, value] of Object.entries(saved)) w.localStorage.setItem(key, value)
    w.matchMedia = () => ({ matches: false, addEventListener() {}, removeEventListener() {} })
    for (const script of scripts) {
      assert(!script.type || script.type === 'text/javascript', 'expected classic JS')
      const source = asset(script, 'src')
      assert(source.trim(), 'empty JS')
      w.eval(source)
    }
    const click = selector => { const el = d.querySelector(selector); el.focus(); el.click() }
    // Simulate the event target and bubbling, not native default actions.
    const key = (key, modifiers = {}) => d.activeElement.dispatchEvent(
      new w.KeyboardEvent('keydown', { ...modifiers, key, bubbles: true, cancelable: true }))
    return { w, d, all, click, key, q: selector => d.querySelector(selector), assert,
      wait: ms => new Promise(resolve => setTimeout(resolve, ms)) }
  } catch (error) {
    w.close()
    throw error
  }
}

// Print a launcher with the selected dependency bound once. The server only
// receives the launcher path and never runs the page or installs packages.
if (require.main === module) {
  const dir = fs.realpathSync(process.argv[2])
  assert.equal(JSON.parse(fs.readFileSync(path.join(dir, 'package.json'), 'utf8')).name, 'jsdom')
  console.log('module.exports = require(' + JSON.stringify(__filename) +
    ').bind(null,' + JSON.stringify(dir) + ')')
}
