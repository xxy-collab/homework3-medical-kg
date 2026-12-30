const {chromium}=require('playwright'),path=require('path')
;(async()=>{
 const b=await chromium.launch({channel:'chrome',headless:true})
 try{
 const p=await b.newPage()
 await p.goto('file://'+path.resolve('docs/report.html'))
 await p.emulateMedia({media:'print'})
 await p.evaluate(()=>document.fonts.ready)
 const gap=await p.evaluate(()=>[...document.querySelectorAll('section')].map(e=>Math.round(e.querySelector('footer').getBoundingClientRect().top-e.querySelector('header').previousElementSibling.getBoundingClientRect().bottom)))
 console.log('bottom gaps',gap)
 if(await p.evaluate(()=>[...document.images].some(x=>!x.naturalWidth)))throw Error('missing image')
 await p.pdf({path:'output/pdf/医疗知识图谱对话系统-实验报告.pdf',printBackground:true,preferCSSPageSize:true})
 if(Math.min(...gap)<8)throw Error('layout needs attention')
 }finally{await b.close()}
})()
