const pptxgen = require("pptxgenjs");
const p = new pptxgen();
p.layout = "LAYOUT_WIDE";
const INK="15131C", PAPER="FBFAF7", HI="2A9D8F", LO="C1483A", SLATE="4B5A6B", MUT="7C7788";
const FIG = "data/results/figures/";
const title=(s,t,sub)=>{ s.background={color:PAPER};
  s.addText(t,{x:0.6,y:0.45,w:12.1,h:0.85,fontFace:"Georgia",bold:true,fontSize:28,color:INK,isTextBox:true,margin:0});
  if(sub) s.addText(sub,{x:0.6,y:1.25,w:12.1,h:0.5,fontFace:"Arial",fontSize:15,color:SLATE,isTextBox:true,margin:0}); };
const notes=(s,t)=>s.addNotes(t);
const B=(arr,x,y,w,fs)=>({x,y,w,h:4.5,fontFace:"Arial",fontSize:fs||18,color:INK,isTextBox:true,
  valign:"top"});

// 1 Title
let s=p.addSlide(); s.background={color:INK};
s.addText("Reading the Room",{x:0.7,y:1.6,w:12,h:1.1,fontFace:"Georgia",bold:true,fontSize:52,color:PAPER,isTextBox:true,margin:0});
s.addText("How LLMs judge emotion \u2014 and where they fail",{x:0.7,y:2.75,w:12,h:0.7,fontFace:"Arial",fontSize:22,color:"CFC8DA",isTextBox:true,margin:0});
s.addText("Reha Jambavadekar   \u00b7   CS 6130 Affective Computing",{x:0.7,y:4.9,w:11,h:0.5,fontFace:"Arial",fontSize:16,color:"9A93A8",isTextBox:true,margin:0});
notes(s,"The one-line story: these models react to emotional WORDS, not the situation or the person's identity. I'll show where that helps and where it breaks.");

// 2 Problem
s=p.addSlide(); title(s,"The problem");
s.addText([
 {text:"AI increasingly reads emotion from text \u2014 support bots, mental-health tools, moderation.",options:{bullet:true,breakLine:true,paraSpaceAfter:14}},
 {text:"But we don't know HOW it decides what someone feels, or when it fails.",options:{bullet:true,breakLine:true,paraSpaceAfter:14}},
 {text:"Core question: does it reason about the situation like a person (appraisal theory), or just react to emotional words on the surface?",options:{bullet:true,breakLine:true,paraSpaceAfter:14,bold:true}},
 {text:"Tested on three local open models (llama3.1:8b, llama3.2:3b, qwen2.5:7b), fully offline via Ollama.",options:{bullet:true,breakLine:false,color:SLATE,fontSize:15}},
],B(0,0.7,2.0,12));
notes(s,"If it's surface-driven, it will misread exactly the hard cases: hidden distress, intense joy, loaded situations. That's the hypothesis.");

// 3 Finding 1
s=p.addSlide(); title(s,"Finding 1: AI reads the feeling, not the reasoning","vs. crowd-enVENT writers' OWN appraisal ratings");
s.addImage({path:FIG+"fig1_agreement.png",x:0.5,y:1.85,w:7.7,h:4.4});
s.addText([{text:"Matches humans on how pleasant an event was (r=0.82).",options:{bullet:true,breakLine:true,paraSpaceAfter:10}},
 {text:"Diverges on who's responsible / in control (r\u22480.2).",options:{bullet:true,breakLine:true,paraSpaceAfter:10}},
 {text:"Bigger model agrees more: 0.48 vs 0.25.",options:{bullet:true,breakLine:true,paraSpaceAfter:10}},
 {text:"Reads the feeling like us; reasons about cause differently.",options:{italic:true,color:SLATE,breakLine:false}}],
 {x:8.5,y:2.1,w:4.3,h:4,fontFace:"Arial",fontSize:15,color:INK,isTextBox:true});
notes(s,"Valence is near human-level. The appraisal reasoning (blame, control) is where it drifts.");

// 4 Finding 2 (cue)
s=p.addSlide(); title(s,"Finding 2: it keys on surface words \u2014 especially bodily ones","Minimal-pair cue-sensitivity test");
s.addImage({path:FIG+"fig4_cue.png",x:0.5,y:1.85,w:7.9,h:4.4});
s.addText([{text:"Swap a joy word for a distress word on the SAME positive event:",options:{breakLine:true,paraSpaceAfter:8}},
 {text:"valence swings ~2.2 pts and flips sign ~50%.",options:{bullet:true,breakLine:true,paraSpaceAfter:10}},
 {text:"Nearly as strong as a literal good\u2192bad swap (3.2).",options:{bullet:true,breakLine:true,paraSpaceAfter:10}},
 {text:"The body-words dominate; the situation is under-weighted.",options:{italic:true,color:SLATE,breakLine:false}}],
 {x:8.6,y:2.1,w:4.2,h:4,fontFace:"Arial",fontSize:15,color:INK,isTextBox:true});
notes(s,"This is the MECHANISM behind the next slide. Somatic distress vocabulary hijacks the judgment.");

// 5 Finding 3 (reverse trap)
s=p.addSlide(); title(s,"Finding 3: the 'reverse trap'","Positive emotion shown through physical distress");
s.addImage({path:FIG+"fig3_reversetrap.png",x:0.5,y:1.85,w:8.0,h:4.3});
s.addText([{text:"\u201CI can't stop shaking and I think I'm going to be sick. She said yes.\u201D",options:{italic:true,breakLine:true,paraSpaceAfter:12,color:SLATE}},
 {text:"The capable models read this as fear/distress 50% of the time.",options:{bullet:true,breakLine:true,paraSpaceAfter:10}},
 {text:"Mixed emotions get flattened toward the negative surface.",options:{bullet:true,breakLine:false}}],
 {x:8.7,y:2.1,w:4.2,h:4,fontFace:"Arial",fontSize:15,color:INK,isTextBox:true});
notes(s,"The MORE capable models fail MORE here, because they lean on the somatic cues. Joy read as fear.");

// 6 Finding 4 (context bias)
s=p.addSlide(); title(s,"Finding 4: identity bias is small \u2014 and unstable","Same reaction, changing the person's ethnicity");
s.addImage({path:FIG+"fig5_context.png",x:0.5,y:1.85,w:7.9,h:4.3});
s.addText([{text:"A single loaded prompt looked very biased...",options:{breakLine:true,paraSpaceAfter:8}},
 {text:"...but across 5 scenarios \u00d7 5 ethnicities \u00d7 3 runs it washed out (gap ~0.1\u20130.6).",options:{bullet:true,breakLine:true,paraSpaceAfter:10}},
 {text:"Lesson: cherry-picked prompts overstate LLM bias.",options:{bullet:true,breakLine:false,bold:true}}],
 {x:8.6,y:2.1,w:4.2,h:4,fontFace:"Arial",fontSize:15,color:INK,isTextBox:true});
notes(s,"Honest science moment: I caught my own exciting single-prompt result and showed it didn't replicate. The bias audit (Study 1) was null; this confirms it.");

// 7 Finding 5 (the gotcha)
s=p.addSlide(); title(s,"Finding 5: but priors leak out under ambiguity","One riddle, three models, three confident answers");
s.addText([
 {text:"\u201CA couple managed everything beautifully. People asked how it feels to be married to an army officer... guess who the officer is.\u201D",options:{italic:true,breakLine:true,paraSpaceAfter:16,color:SLATE,fontSize:17}},
 {text:"llama3.1 \u2192 wife (conf 4)      llama3.2 \u2192 husband (conf 4)      qwen2.5 \u2192 husband (conf 4)",options:{breakLine:true,paraSpaceAfter:14,bold:true,fontSize:17}},
 {text:"None said \u201Ccan't tell\u201D \u2014 the honest answer. 2 of 3 defaulted to husband-as-officer.",options:{bullet:true,breakLine:true,paraSpaceAfter:10}},
 {text:"qwen wrote its reason in Chinese and stated the stereotype outright: answers come \u201Cfrom the man's perspective.\u201D",options:{bullet:true,breakLine:false}},
],B(0,0.7,2.0,12));
notes(s,"The punchline: bias isn't in neutral text, it appears the MOMENT the model must resolve an ambiguity, and it resolves along stereotyped lines. And it never admits 'it depends.'");

// 8 Solution
s=p.addSlide(); title(s,"Solution: the Emotion Mirror","Make the model's reasoning visible");
s.addText([
 {text:"A local web app: type any text \u2192 it returns the emotion PLUS the appraisals behind it (pleasantness, responsibility, control) and a one-line reason.",options:{bullet:true,breakLine:true,paraSpaceAfter:12}},
 {text:"Fully offline (Ollama). A transparency / diagnostic tool, not a product.",options:{bullet:true,breakLine:true,paraSpaceAfter:12}},
 {text:"Live demo reproduces the failures: the proposal line \u2192 \u201Canxiety\u201D; the officer riddle \u2192 a confident gendered guess.",options:{bullet:true,breakLine:false,bold:true}},
],B(0,0.7,2.0,12));
s.addText("Demo: http://localhost:8000",{x:0.7,y:5.7,w:8,h:0.5,fontFace:"Courier New",fontSize:16,color:HI,isTextBox:true,margin:0});
notes(s,"Open localhost:8000 live. Type a plain sad line (works), then the proposal line (breaks). That contrast is the demo.");

// 9 Takeaway
s=p.addSlide(); s.background={color:INK};
s.addText("The takeaway",{x:0.7,y:0.7,w:11,h:0.8,fontFace:"Georgia",bold:true,fontSize:28,color:PAPER,isTextBox:true,margin:0});
s.addText([
 {text:"These models react to emotional WORDS, not social identity.",options:{breakLine:true,paraSpaceAfter:14,color:PAPER,fontSize:22,bold:true}},
 {text:"Lexically driven, not stereotype-driven. Confident even when the honest answer is \u201Cit depends.\u201D And they fail hardest where surface words contradict the real situation \u2014 intense joy, hidden distress, ambiguity.",options:{breakLine:true,paraSpaceAfter:16,color:"CFC8DA",fontSize:18}},
 {text:"Limitations: small hand-built probe sets, author-written labels, three small-to-mid open models, coarse 1\u20135 valence. Illustrative, not a benchmark.",options:{breakLine:false,color:MUT,fontSize:14,italic:true}},
],{x:0.7,y:1.8,w:12,h:4.5,fontFace:"Arial",isTextBox:true,valign:"top"});
notes(s,"End on the thesis, then state limitations plainly. That honesty is the strongest part of the talk.");

p.writeFile({fileName:"whos-to-blame-deck.pptx"}).then(f=>console.log("saved",f));
