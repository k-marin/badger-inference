// BADGER_AGENT_JSDOM=/absolute/path/to/jsdom node --test tests/local-dom.test.cjs
const test = require('node:test')
const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const os = require('node:os')
const open = require('../native/flash-next/local-dom.cjs')
const jsdom = process.env.BADGER_AGENT_JSDOM

test('standalone DOM loader validates assets before app tests', {skip: !jsdom}, t => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'badger-dom-'))
  const cwd = process.cwd()
  t.after(() => {
    process.chdir(cwd)
    fs.rmSync(dir, {recursive: true, force: true})
  })
  process.chdir(dir)
  const page = '<link rel="stylesheet" href="a.css"><button></button><script src="a.js"></script>'
  fs.writeFileSync('index.html', page)
  fs.writeFileSync('a.css', 'button {color: blue}')
  fs.writeFileSync('a.js', 'document.querySelector("button").onclick=()=>localStorage.x="1"')
  const launcher = require('node:child_process').execFileSync(process.execPath, [
    require.resolve('../native/flash-next/local-dom.cjs'), jsdom
  ])
  fs.writeFileSync('open.cjs', launcher)
  const openPage = require(path.join(dir, 'open.cjs'))
  const first = openPage()
  first.click('button')
  assert.equal(first.d.activeElement, first.q('button'))
  const seen = []
  first.q('button').addEventListener('keydown', event => {
    seen.push(event.key)
    event.preventDefault()
  })
  first.d.addEventListener('keydown', event => seen.push(event.target.tagName))
  assert.equal(first.key('ArrowRight'), false)
  assert.deepEqual(seen, ['ArrowRight', 'BUTTON'])
  const next = openPage({...first.w.localStorage})
  assert.equal(next.w.localStorage.x, '1')
  next.w.close()
  first.w.close()
  for (const attr of ['style="display:none"', 'onclick="x()"']) {
    fs.writeFileSync('index.html', page + '<svg ' + attr + '></svg>')
    assert.throws(() => open(jsdom), /inline/)
  }
  fs.writeFileSync('index.html', page.replace('a.js','https://example.invalid/app.js'))
  assert.throws(() => open(jsdom), /relative asset/)
  fs.writeFileSync('index.html', page)
  fs.unlinkSync('a.js')
  fs.symlinkSync(__filename,'a.js')
  assert.throws(() => open(jsdom), /outside workspace/)
})
