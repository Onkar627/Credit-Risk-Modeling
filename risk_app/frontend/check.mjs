import fs from 'node:fs'
import {transformWithEsbuild} from 'vite'
import assert from 'node:assert/strict'
let code=fs.readFileSync('src/main.jsx','utf8').split("createRoot(document")[0].replace("import './style.css'",'')
code+=`
import {renderToString} from 'react-dom/server'
export const page=()=>renderToString(<App/>)
export const check=d=>[Portfolio,Comparison,Simulator,Drivers].map(C=>renderToString(<C data={d}/>))
`
const data=JSON.parse(fs.readFileSync('../snapshot.json','utf8'))
const render=async(mode)=>{
 const out=await transformWithEsbuild(code,'check.jsx',{jsx:'automatic',define:{
   'import.meta.env.MODE':JSON.stringify(mode),__SNAPSHOT__:JSON.stringify(data)
 }})
 fs.writeFileSync('src/checktmp.mjs',out.code)
 return import('./src/checktmp.mjs?mode='+mode)
}
try {
 const mod=await render('production')
 const [portfolio,comparison,snapshot]=mod.check(data)
 assert(portfolio.includes('$148.32M')&&portfolio.includes('26.87%'))
 assert(comparison.includes('0.6656')&&comparison.includes('0.6512'))
 assert(snapshot.includes('--live'))
 const live=mod.check({...data,mode:'live',categories:{emp_length:['5 years'],purpose:['credit_card'],home_ownership:['RENT']}})[2]
 assert(live.includes('Compare predictions'))
 const demo=await render('demo')
 const page=demo.page()
 assert(page.includes('GitHub')&&page.includes('Risk drivers')&&page.includes('$148.32M'))
 assert(!page.includes('Simulator')&&!page.includes('Loading portfolio'))
 assert(demo.check(data)[3].includes('0.0600'))
 console.log('React rendering checks passed.')
}finally{fs.unlinkSync('src/checktmp.mjs')}
