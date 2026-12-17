import fs from 'node:fs'
import {transformWithEsbuild} from 'vite'
import assert from 'node:assert/strict'
let code=fs.readFileSync('src/main.jsx','utf8').split("createRoot(document")[0].replace("import './style.css'",'')
code+=`
import {renderToString} from 'react-dom/server'
export const check=d=>[Portfolio,Comparison,Simulator].map(C=>renderToString(<C data={d}/>))
`
const out=await transformWithEsbuild(code,'check.jsx',{jsx:'automatic'})
fs.writeFileSync('src/checktmp.mjs',out.code)
try {
 const mod=await import('./src/checktmp.mjs')
 const data=JSON.parse(fs.readFileSync('../snapshot.json','utf8'))
 const [portfolio,comparison,snapshot]=mod.check(data)
 assert(portfolio.includes('$148.32M')&&portfolio.includes('26.87%'))
 assert(comparison.includes('0.6656')&&comparison.includes('0.6512'))
 assert(snapshot.includes('--live'))
 const live=mod.check({...data,mode:'live',categories:{emp_length:['5 years'],purpose:['credit_card'],home_ownership:['RENT']}})[2]
 assert(live.includes('Compare predictions'))
 console.log('React rendering checks passed.')
}finally{fs.unlinkSync('src/checktmp.mjs')}
