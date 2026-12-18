// Server-side rendering checks for every dashboard view, using the pipeline's snapshot.
import fs from 'node:fs'
import assert from 'node:assert/strict'
import {transformWithEsbuild} from 'vite'

let code = fs.readFileSync('src/main.jsx', 'utf8').split('createRoot(document')[0].replace("import './style.css'", '')
code += `
import {renderToString} from 'react-dom/server'
export const page = () => renderToString(<App/>)
export const views = d => [Portfolio, Comparison, Simulator, Drivers, Strategy].map(C => renderToString(<C data={d}/>))
`
const data = JSON.parse(fs.readFileSync('../snapshot.json', 'utf8'))
const render = async mode => {
  const out = await transformWithEsbuild(code, 'check.jsx', {
    jsx: 'automatic',
    define: {'import.meta.env.MODE': JSON.stringify(mode), __SNAPSHOT__: JSON.stringify(data)},
  })
  fs.writeFileSync('src/checktmp.mjs', out.code)
  return import('./src/checktmp.mjs?mode=' + mode)
}
const money = x => '$' + (x / 1e6).toFixed(2) + 'M'

try {
  const local = await render('production')
  const [portfolio, comparison, snapshot, drivers, strategy] = local.views(data)
  const [enhanced, independent] = data.models
  assert(portfolio.includes(money(enhanced.loss[0])) && portfolio.includes(enhanced.rows[9][1].toFixed(2) + '%'))
  assert(comparison.includes(enhanced.auc.toFixed(4)) && comparison.includes(data.benchmark[0].toFixed(4)))
  assert(comparison.includes(independent.auc.toFixed(4)))
  assert(snapshot.includes('--live'))
  const top = [...data.importance].sort((a, b) => b[1] - a[1])[0]
  assert(drivers.includes(top[0]) && drivers.includes(top[1].toFixed(4)))
  const at80 = data.strategy.independent.find(row => Math.round(row[0] * 100) === 80)
  assert(strategy.includes((at80[1] * 100).toFixed(2) + '%') && strategy.includes((at80[2] * 100).toFixed(2) + '%'))
  // Use the pipeline's exact count even at cutoffs where rounding conventions differ.
  assert(strategy.includes(at80[5].toLocaleString('en-US')) && strategy.includes(money(at80[6])))
  const live = local.views({...data, mode: 'live', categories: {emp_length: ['5 years'], purpose: ['credit_card'], home_ownership: ['RENT']}})[2]
  assert(live.includes('Compare predictions'))

  const demo = (await render('demo')).page()
  for (const text of ['GitHub', 'Approval strategy', 'Risk drivers', money(enhanced.loss[0])]) assert(demo.includes(text), text)
  assert(!demo.includes('Simulator') && !demo.includes('Loading portfolio'))
  console.log('React rendering checks passed.')
} finally {
  fs.unlinkSync('src/checktmp.mjs')
}
