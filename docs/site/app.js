'use strict'
const $=id=>document.getElementById(id), main=document.querySelector('main')
const D=DATA, stats=D.stats, B=D.summary.V2, pages={overview:'概览',graph:'知识图谱',search:'实体检索',qa:'问答回放',compare:'方法对比',eval:'实验评测'}
const labels={Disease:'疾病',Symptom:'症状',Drug:'药物',Examination:'检查'}
const rel={HAS_SYMPTOM:'关联症状',USES_DRUG:'提及药物',RECOMMENDS_EXAM:'关联检查',RELATED_DISEASE:'相关疾病'}
const cats={forward:'正向查询',reverse:'反向查询',count:'计数',common:'共同症状',two_symptoms:'双症状',multihop:'两跳',unsupported:'越界与写入'}
const colors={Disease:'#00a69b',Symptom:'#53abef',Drug:'#8790ef',Examination:'#f6b52e'}
const types=Object.keys(labels), methods=['旧规则','无 Schema','有 Schema','Schema + 示例']
const ico={Disease:'M4 3v5a5 5 0 0 0 10 0V3M3 3h3m6 0h3M9 13v3a5 5 0 0 0 10 0v-4M16 9a3 3 0 1 0 6 0 3 3 0 1 0-6 0',
Drug:'M4 13L13 4A5 5 0 0 1 20 11L11 20A5 5 0 0 1 4 13M8 9L15 16',
Symptom:'M2 12h5l3-9 4 18 3-9h5',Examination:'M9 2h6M10 2v7L4 19Q3 22 6 22h12Q21 22 20 19L14 9V2M7 14h10',
nodes:'M10 5a2 2 0 1 0 4 0 2 2 0 1 0-4 0M12 7v5M5 16v-4h14v4M3 19a2 2 0 1 0 4 0 2 2 0 1 0-4 0M17 19a2 2 0 1 0 4 0 2 2 0 1 0-4 0',
edges:'M2 7l10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5',
docs:'M9 4H5v18h14V4h-4M9 2h6v4H9zM9 11h6M9 16h6',
db:'M3 6c0-5 18-5 18 0s-18 5-18 0v12c0 5 18 5 18 0V6M3 12c0 5 18 5 18 0',
moon:'M21 14A9 9 0 0 1 10 3a9.3 9.3 0 1 0 11 11Z',
sun:'M7 12a5 5 0 1 0 10 0 5 5 0 1 0-10 0M12 1v2m0 18v2M1 12h2m18 0h2M4 4l2 2m12 12 2 2M4 20l2-2M18 6l2-2'}
const icon=(k,x=0,y=0,size=24)=>`<svg class="ico" x="${x}" y="${y}" width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${ico[k]}"/></svg>`
const esc=s=>String(s??'').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;')
const pct=x=>(100*x).toFixed(1)+'%', key=t=>`<i class="key" style="background:${colors[t]}"></i>`
const panel=s=>'<section class="panel">'+s+'</section>'
const title=(a,b,c='')=>`<div class="line title"><div><h1>${a}</h1><p>${b}</p></div>${c}</div>`
const table=(cols,rows)=>`<div class="overflow space"><table><thead><tr>${cols.map(x=>'<th>'+x+'</th>').join('')}</tr></thead><tbody>${rows.map(row=>'<tr>'+row.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')}</tbody></table></div>`
const bars=rows=>'<div class="bars">'+rows.map(([n,x],i)=>`<div class="bar"><span>${n}</span><div><i style="background:${Object.values(colors)[i%4]};width:${pct(x)}"></i></div><strong>${pct(x)}</strong></div>`).join('')+'</div>'
const nodes=new Map(D.nodes.map(n=>[n[0],n])), links=n=>D.edges.filter(e=>e[0]===n||e[1]===n).sort((a,b)=>b[3]-a[3])
const other=(n,e)=>n===e[0]?e[1]:e[0], type=n=>nodes.get(n)[1]
let center='糖尿病',filter='',cur=0,edgeIndex=0,cat='',entityType='',searchTerm='',page='',offset=0
function theme(dark){
 document.documentElement.classList.toggle('dark',dark)
 $('theme').innerHTML=icon(dark?'sun':'moon')
 try{localStorage.setItem('kg-theme',dark?'dark':'light')}catch{}
}
$('theme').onclick=()=>theme(!document.documentElement.classList.contains('dark'))
try{theme(localStorage.getItem('kg-theme')==='dark')}catch{theme(false)}
function chart(n,neighbors,mobile){
 const w=mobile?352:770,h=mobile?330:342,x=w/2,y=h/2,r=mobile?33:53
 const pos=mobile?[[104,29],[60,95],[53,175],[78,254],[157,297],[247,260],[297,182],[288,97],[242,29]]:[[281,47],[174,90],[136,168],[180,245],[282,296],[491,296],[590,242],[634,168],[596,89],[489,47]]
 let lines='',dots=''
 neighbors.slice(0,pos.length).forEach((z,i)=>{
   const [a,b]=pos[i],left=a<x,rd=mobile?16:24,t=type(z),lab=z.length>(mobile?6:5)?z.slice(0,mobile?5:4)+'…':z
   const tx=mobile?a:a+(left?-1:1)*(rd+10),ty=mobile?b+32:b+5
   lines+=`<path class="wire" d="M${x} ${y} C${(x+a)/2} ${y},${(x+a)/2} ${b},${a} ${b}"/>`
   dots+=`<g role="button" tabindex="0" aria-label="查看${esc(z)}" data-node="${esc(z)}"><title>${esc(z)}</title><circle cx="${a}" cy="${b}" r="${rd}" fill="${colors[t]}"/><g color="white">${icon(t,a-12,b-12)}</g><text x="${tx}" y="${ty}" text-anchor="${mobile?'middle':left?'end':'start'}">${esc(lab)}</text></g>`
 })
 return `<svg class="net ${mobile?'mobile':'desktop'}" viewBox="0 0 ${w} ${h}" aria-label="以${esc(n)}为中心的邻接关系">${lines}${dots}<circle cx="${x}" cy="${y}" r="${r}" fill="#008c80"/>${n.length<5?`<g color="white">${icon(type(n),x-12,y-28)}</g>`:''}<text x="${x}" y="${y+(n.length<5?19:5)}" text-anchor="middle" class="central" style="font-size:${Math.min(mobile?15:20,1.7*r/n.length)}px">${esc(n)}</text></svg>`
}
const pair=(n,ns)=>chart(n,ns,false)+chart(n,ns,true)
function overview(){
 let v=0
 const grad=types.map(t=>{let start=v;v+=stats.types[t]*100/stats.nodes;return colors[t]+' '+start+'% '+v+'%'}).join(',')
 const ns=['高血压','尿常规','多饮','乏力','胰岛素','多尿','消瘦','糖尿病肾病','血糖','二甲双胍'].filter(n=>links('糖尿病').some(e=>other('糖尿病',e)===n))
 return title('图谱概览','从内科问答到可追溯的实体关系，浏览本地重建的 V2 图谱。','<a class="cta" href="#graph">探索图谱　→</a>')+
 '<div class="grid four">'+[['nodes',stats.nodes,'实体总数'],['edges',stats.edges,'关系总数'],['docs',stats.sources,'关系证据'],['db',D.clean.kept,'有效对话']].map(([i,n,k])=>`<div class="panel stat">${icon(i)}<div><b>${n.toLocaleString('en-US')}</b><p>${k}</p></div></div>`).join('')+'</div>'+
 '<div class="grid split">'+panel('<div class="line"><h2>疾病图谱示例</h2><small>糖尿病 · 点击节点探索</small></div>'+pair('糖尿病',ns))+
 panel(`<h2>实体构成</h2><div class="ring" style="background:conic-gradient(${grad})"><div><b>${stats.nodes}</b><small>实体总数</small></div></div>`+types.map(t=>`<div class="line legend"><span>${key(t)}${labels[t]}</span><span>${stats.types[t]}　<small>${pct(stats.types[t]/stats.nodes)}</small></span></div>`).join(''))+'</div>'+
 panel('<div class="line"><h2>Text2Cypher 方法对比</h2><a href="#compare" class="cta">逐题查看 →</a></div><small>原版 TuGraph · 150 题严格匹配率（含明确拒答）</small>'+bars(D.history.map((r,i)=>[methods[i],r.correct/150])))
}
function graph(){
 const all=links(center),es=all.filter(e=>!filter||e[2]===filter)
 const ns=[...new Set(es.map(e=>other(center,e)))],show=ns.slice(offset,offset+9)
 const e=es[edgeIndex]||es[0]
 return title('知识图谱','点击节点切换中心，点选右侧关系查看支持次数和示例来源。','<a class="cta" href="#search">检索全部实体 →</a>')+
 `<div class="row space"><select aria-label="中心实体" id="center">${D.nodes.map(([n,t])=>`<option value="${esc(n)}" ${n===center?'selected':''}>${esc(n)} · ${labels[t]}</option>`).join('')}</select>
 ${['',...Object.keys(rel)].map(k=>`<button data-filter="${k}" class="${filter===k?'active':''}">${rel[k]||'全部关系'}</button>`).join('')}</div>`+
 '<div class="grid split">'+panel(`<div class="line"><h2>${esc(center)} · ${ns.length} 个邻居</h2><button data-node="糖尿病">重置</button></div>`+
 (e?pair(center,show):'<p class="space">没有符合筛选条件的关系。</p>')+
 `<div class="line"><small>${types.map(t=>key(t)+labels[t]).join('　')}</small>${ns.length>9?'<button id="more">下一组 '+(1+offset/9)+' / '+Math.ceil(ns.length/9)+'</button>':''}</div>`+
 (e?`<div class="note"><b>${esc(e[0])} → ${rel[e[2]]} → ${esc(e[1])}</b><p>${e[3]} 条对话支持　·　示例来源 ${e[4]}　·　仅限原对话语境</p><button class="space" data-node="${esc(other(center,e))}">以${esc(other(center,e))}为中心 →</button></div>`:''))+
 panel(`<h2>关联记录 · ${es.length}</h2><div class="list">${es.map((a,i)=>`<button class="item line ${e===a?'selected':''}" data-link="${i}"><span>${key(type(other(center,a)))}${esc(other(center,a))}</span><small>${a[0]===center?'→':'←'} ${rel[a[2]]} · ${a[3]}</small></button>`).join('')}</div>`)+'</div>'
}
function search(){
 return title('实体检索','按名称或类别查找图中实体。提及次数来自去重后的问答文本。')+
 panel(`<div class="row"><input id="search" aria-label="搜索实体" placeholder="输入实体名称，如乙肝" value="${esc(searchTerm)}"><select aria-label="实体类别" id="type">${['',...types].map(t=>`<option value="${t}" ${t===entityType?'selected':''}>${labels[t]||'全部类别'}</option>`).join('')}</select></div><div id="matches"></div>`)
}
function matches(){
 let ns=D.nodes.filter(([n,t])=>(!entityType||entityType===t)&&n.toLowerCase().includes(searchTerm.trim().toLowerCase())).sort((a,b)=>b[2]-a[2])
 $('matches').innerHTML='<p class="space">匹配 '+ns.length+' 项</p>'+ (ns.length?table(['实体名称','实体类型','提及次数','关联边数','详情'],ns.map(([n,t,v])=>[esc(n),key(t)+labels[t],v,links(n).length,`<button data-node="${esc(n)}">查看图谱 →</button>`])):'没有匹配的实体，请尝试更短的名称。')
}
function answer(v){return Array.isArray(v)?v.length?esc(v.join('、')):'空集':esc(v??'无返回结果')}
function block(name,r){
 return panel(`<div class="line"><h2>${name}</h2><span class="tag ${r.ok?'':'bad'}">${r.ok?'匹配':'未匹配'} · ${r.state}</span></div><pre>${esc(r.cy||'未生成可执行的查询')}</pre><div class="answer">${r.state==='已拒答'?'当前图谱不支持该问题，或请求涉及写操作。':answer(r.a)}</div>`)
}
function qa(compare){
 const q=D.qa[cur],items=D.qa.filter(d=>(!cat||cat===d.cat))
 return title(compare?'方法对比':'问答回放',compare?'原版 TuGraph 的四组历史输出。按严格口径复算，生成错误不算拒答。':'V2 本地实测记录，可选择预设问题查看查询和结果。此处不调用在线模型。')+
 panel(`<div class="row"><select id="cat" aria-label="问题类别"><option value="">全部类别</option>${Object.keys(cats).map(k=>`<option value="${k}" ${k===cat?'selected':''}>${cats[k]}</option>`).join('')}</select><select id="question" aria-label="选择问题" style="flex:1">${items.map(r=>`<option value="${D.qa.indexOf(r)}" ${q===r?'selected':''}>${r.id}　${esc(r.q)}</option>`).join('')}</select><button id="next">下一题 →</button></div>`)+
 `<div class="line space"><h2>${q.id}　${esc(q.q)}</h2><a href="#${compare?'qa':'compare'}" class="cta">${compare?'查看新版回放':'对比旧版方法'} →</a></div>`+
 (compare?panel('<b>原版标准答案</b><p>'+ (q.cat==='unsupported'?'拒答':answer(q.gold))+'</p>')+'<div class="grid two space">'+q.archive.map((r,i)=>block(methods[i],r)).join('')+'</div>':
 block('规则生成 · '+cats[q.cat],q.current)+
 (Array.isArray(q.current.a)&&q.current.a.length?'<div class="space">'+panel('<h2>继续探索</h2><div class="chips space">'+q.current.a.map(n=>`<button data-node="${esc(n)}">${key(type(n))}${esc(n)}</button>`).join('')+'</div>')+'</div>':'')) 
}
function experiment(){
 if(!D.experiments)return ''
 const rows=D.experiments.map((r,i)=>[methods[i+1],r.correct+' / 40',r.generated+' 次',r.median_generated_seconds+' s'])
 const sample=D.extra.find(r=>r.changed)
 return '<div class="grid two">'+panel('<h2>Qwen · 新增 40 题实测</h2>'+table(['设置','匹配数','推理','中位耗时'],rows)+'<p>同一台电脑运行 3B 量化模型。每组 5 题被输入检查拦截，耗时只统计实际推理。</p>')+
 panel('<h2>实体归一化 · 同一批模型输出</h2><p class="space">“'+esc(sample.q)+'”</p><pre>'+esc(sample.before)+'</pre><pre>'+esc(sample.cy)+'</pre><p>按节点类型匹配词典，正确数从 '+D.experiments[2].correct+' 提升至 '+D.binding.correct+'，修复 '+D.binding.fixed.length+' 题。</p>')+'</div>'
}
function evaluate(){
 return title('实验评测','对比历史实验和本地复测。不同数据库、图版本及计时方式的结果分开呈现。')+
 '<div class="grid two">'+panel('<h2>原版 TuGraph · 严格复算</h2>'+table(['方法','正确 / 150','执行率¹','中位秒数'],D.history.map((r,i)=>[methods[i],r.correct,pct(r.execution_rate),r.median_latency_s]))+'<small>¹ 分母为 132 道可查询问题。历史模型为 Qwen2.5-3B-Instruct。</small>')+
 panel('<h2>V2 · 40 道补充测试</h2>'+bars(Object.entries(B.extra.by_category).map(([n,[a,b]])=>[n+' '+a+'/'+b,a/b]))+'<small>口语改写仍有漏检。开发测试不能代表新用户的正确率。</small>')+'</div>'+
 '<div class="grid two">'+panel('<h2>图谱重建前后</h2>'+table(['指标','V1','V2'],[['节点',338,stats.nodes],['关系',1368,stats.edges],['AI 复核支持 / 32',D.review.supported.V1,D.review.supported.V2],['有多条证据的关系','—',stats.repeated]])+'<p>每种关系各抽 8 条。AI 仅核对文本能否支持三元组，不能替代人工标注。</p>')+
 panel('<h2>同一 V2 图 · 规则回归</h2>'+table(['题型','原规则重放','新规则实测'],Object.keys(cats).map(k=>[cats[k],B.rule.by_category[k].join('/'),B.new.by_category[k].join('/')]))+
 `<small>150 题用于调试，含 ${B.new.empty_lists} 道空列表。生成与执行的中位耗时 ${B.new.median_ms} ms，P95 为 ${B.new.p95_ms} ms。</small>`)+'</div>'+
 experiment()+panel('<h2>新规则未命中的补充问题</h2>'+D.extra.filter(r=>!r.ok).map(r=>`<p class="space">${r.id}　${esc(r.q)}　·　未能识别症状意图</p>`).join(''))
}
function choose(n){center=n;filter='';offset=edgeIndex=0;if(page==='graph')render();else location.hash='graph'}
function render(){
 page=location.hash.slice(1)
 if(!Object.hasOwn(pages,page)) page='overview'
 document.querySelector('nav').innerHTML=Object.keys(pages).map(k=>`<a href="#${k}" class="${page===k?'on':''}" ${page===k?'aria-current="page"':''}>${pages[k]}</a>`).join('')
 document.title=pages[page]+' · 医疗图谱'
 main.innerHTML=({overview,graph,search,qa:()=>qa(false),compare:()=>qa(true),eval:evaluate})[page]()
 if(page==='search'){matches();$('search').oninput=e=>{searchTerm=e.target.value;matches()};$('type').onchange=e=>{entityType=e.target.value;matches()}}
 if(page==='graph')$('center').onchange=e=>choose(e.target.value)
 if($('question')){
   $('question').onchange=e=>{cur=+e.target.value;render()}
   $('cat').onchange=e=>{cat=e.target.value;cur=D.qa.findIndex(d=>!cat||cat===d.cat);render()}
   $('next').onclick=()=>{do{cur=(cur+1)%D.qa.length}while(cat&&D.qa[cur].cat!==cat);render()}
 }
}
main.onclick=e=>{
 let b=e.target.closest('[data-node],[data-filter],[data-link],#more')
 if(!b)return
 if(b.dataset.node)return choose(b.dataset.node)
 if(b.dataset.filter!==undefined){filter=b.dataset.filter;edgeIndex=offset=0}
 let es=links(center).filter(x=>!filter||x[2]===filter),ns=[...new Set(es.map(x=>other(center,x)))]
 if(b.id==='more'){offset=offset+9>=ns.length?0:offset+9;edgeIndex=es.findIndex(x=>other(center,x)===ns[offset])}
 if(b.dataset.link!==undefined){edgeIndex=+b.dataset.link;offset=Math.floor(ns.indexOf(other(center,es[edgeIndex]))/9)*9}
 const scroll=document.querySelector('.list')?.scrollTop
 render()
 if(b.dataset.link!==undefined)document.querySelector('.list').scrollTop=scroll
}
main.onkeydown=e=>{if(e.target.matches('g[role=button]')&&['Enter',' '].includes(e.key)){e.preventDefault();choose(e.target.dataset.node)}}
window.onhashchange=()=>{render();window.scrollTo(0,0)}
render()
