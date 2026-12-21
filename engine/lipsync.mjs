// Rhubarb phoneme lip sync. Usage: node engine/lipsync.mjs <in.pcm (16 kHz mono s16le)> <out.json> [dialog text]
// Bori Baba speaks Hindi, so no dialog text is passed by default: Rhubarb's English word list would
// only confuse it; its phoneme recogniser works on the sound alone.
import { Rhubarb } from "rhubarb-lip-sync-wasm";
import fs from "fs";
const [pcm, out, text] = process.argv.slice(2);
const log = console.log; console.log = () => {};   // silence library debug output
const r = await Rhubarb.getLipSync(fs.readFileSync(pcm), text ? { dialogText: text } : {});
console.log = log;
fs.writeFileSync(out, JSON.stringify(r.mouthCues));
