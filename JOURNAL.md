# Finger-skate journal

Short entries: what I tried, why, what I predicted, what happened, what it looked like.
("Success" for a trick = enough height + right rotation + lands on its wheels + fingers back on deck + no illegal touching in the air.)

## 2026-12-14

### 0. Where things stood
- **Tried:** loaded your old runs and watched them, no training.
- **Found:** `leap_ride` logged a solid straight roll (~7.5 m in 10 s). The steering runs never learned to steer: yaw error stayed ~0.8 rad/s, which is what you get by ignoring the command. Checkpoints from before `leap_steer3` don't load any more (the observation size changed).
- **Looked like:** `leap_steer4` is a great reward hack. The hand lets go and floats up into the sky while the board sits there. `ride_dist` only checks x/y, so hovering 20 cm above the board counts as "riding", and `r_steer_lin` pays for standing still.
- **Likely reason steering failed:** observations are in the board's frame but wrist actions were in the *world* frame. After a turn, "push forward" points somewhere else and the policy can't see that.
- Also fixed: `watch.py --video` crashed (an import inside the function hid `mujoco`).

### 1. Moving the sim onto the 4090
- **Why:** 4.4k steps/s on CPU makes tricks a multi-day project.
- **Tried:** MuJoCo Warp in a separate venv (`skate_gpu`, your `skate` venv is untouched).
- **Happened:** ~100k policy steps/s in a raw physics benchmark. Two surprises: the board sank 2.6 mm into the floor under finger pressure (contacts too soft for a 31 g board, so pops would be mush), and 2 ms steps sometimes made the board explode to 10^12 m/s. Stiffer contacts + 1 ms steps fixed both (2 of 8192 worlds still blow up under random flailing; those get reset).
- Also gave the finger motors the real servo torque limit (0.95 N·m). They were unlimited before.

### 2. First ollie
- **Idea:** don't tell the hand what to do. Write a script for the *board* (height over time, spin, flip) and reward following it. Fingertips may only touch the top of the deck, so it can't just pick the board up.
- **Predict:** cruising and steering in a few minutes. Ollie: it'll find a little tail-tap hop, maybe 30% success, and probably try to cheat first.
- **Happened:** speed control and steering work (yaw error 0.75 -> ~0.2 rad/s, so the frame fix was the right call). Ollies: 0%. Never left the ground once. Prediction badly wrong.
- **Looked like:** a little pair of robot legs carving smooth S-turns. Then you say "ollie" and it just keeps rolling politely.

### 3. Why won't it jump? (a string of failures)
- **ollie2, physically consistent pop script + some mid-air starts:** predicted this would fix it. 0%.
- **Can the hand pop at all?** Brute-force search over finger motions (`experiments/can_it_pop.py`). Standing between the axles it only gets air by kicking the board illegally. With the middle finger on the *tail*: 107 mm of legal clearance. (Unconstrained, it punted the board 39 cm up.) So it was standing in the wrong place.
- **ollie3, foot-placement hint:** 0%. It was scared: standing still paid ~6/step, an ollie added ~50 total, a bail cost ~400. Not jumping was the rational choice.
- **ollie4, standing still no longer pays:** 0%. Feet still glued down; the cruising brain had stopped exploring.
- **pop1, fresh brain that only practises pops:** learned a perfect wind-up (nose to 0.49 rad, wanted 0.50) and then stayed standing on the tail.
- **pop2, reward the fingers for jumping too:** the hand does a lovely 6 cm hop, right on schedule, and **leaves the skateboard on the ground**. Best failure so far.
- **Lesson:** my script asked the board to stop at exactly 0.5 rad, at the moment its momentum should carry it up. Now I reward upward speed through the pop.

### 4. Search finds it, learning makes it reliable
- **Why:** start practice from states the hand can really reach.
- **Tried:** `search_demos.py`, best-of-4096 random motions, refined over 70 rounds, per trick.
- **Happened:** 30-40 mm of legal air for ollie, shuvit, kickflip, heelflip. None landed as a full trick yet.

### 5. Grip tape (your question)
- **Found:** fingertip-on-deck friction was already 1.0 (the bare LEAP tip is 0.5), trucks 0.15 for grinding. Missing: resistance to *twisting* on the tape. Added.
- **Tried:** same ollie search at grip 0.25 to 2.0, two seeds each (`experiments/grip_tape.py`).
- **Predict:** low grip can still pop but can't level the board out; gains flatten above ~1.

- **Happened:** at 0.25 and 0.5 the search can't pop at all (0 mm, both seeds). At 1.0: ~20 mm. At 1.5 and 2.0: the same ~20 mm. Twist resistance: no clear difference for ollies. Keeping 1.0.
- **Prediction:** half right. It does flatten above 1, but low grip was worse than I thought: no pop at all. (Two seeds each and a short search, so trust the big gap, not the small ones.)
- **Looked like:** everyone's still pointing ~50 degrees nose-up at the top of the jump, at every grip level. Levelling out is the next problem, and more grip won't fix it.

### 6. One brain, three air tricks, practising from searched pops
- **Looked at the search's best tries:** the kickflip is real! Full 360 roll, 63 mm up, lands on 4 wheels, while the hand faceplants next to it. The ollie attempt pirouettes sideways.
- **Tried:** `air1`: ollie + shuvit + kickflip, many episodes starting from states along those attempts.
- **Predict:** kickflip is the first to land, since its demo is the best. Ollie (levelling out) is the hardest.
- **Happened:** 0% again after 30M steps. Scored both from the same start: policy ~250 points, the search's attempts ~370-400. So the reward is fine, it just never *finds* the pop. It was close: 0.75 m/s upward, tail just touching the floor, back wheels never lifting.

### 7. A bouncier tail, and learning by imitation
- **Why:** a pop is the tail smacking the floor and rebounding. My stiffened contacts had made the board completely dead.
- **Tried:** gave tail/nose some rebound. Drop test (`experiments/tail_bounce.py`): comes back at 35% of impact speed. **That number is my guess at wood, not a measurement.** Script now takes off at the angle where the tail really hits (0.68 rad). The learner also imitates the searched attempts for its first 300 rounds, fading to zero.
- **Predict:** finally some air. >30% on at least one trick.
- **Happened:** 0% yet again, even while imitating. So I tested one suspicion directly.

### 8. Shaky hands (the actual reason)
- **Tried:** replayed the searched tricks with random shaking added (`experiments/shaky_hands.py`).
- **Happened:** not jumping is worth ~250 points. With steady hands a pop is worth 413-462. At the exploration noise I had been *forcing* (0.45) it's worth 175-196. Break-even is around 0.2.
- **Lesson:** I kept turning exploration up because it wasn't jumping, and that was what made jumping a bad idea.
- **Next (`air3`):** imitate first, let the critic catch up, then fine-tune with steady hands (noise 0.15).
- **Predict:** real air this time. I've been wrong six times, so: kickflip >20%.
- **Happened:** **IT OLLIES.** 0 -> 93% in 25 minutes, 41 mm average clearance, from normal rolling. Kickflip: 0%. Shuvit "0%", see below.
- **Looked like:** a proper ollie. Tail smacks the floor, board snaps up, and the front finger *slides up the grip tape to level the board out*, like a real skater's front foot. Nobody told it to do that. (`film.py` contact sheet.)

### 9. Two broken scoreboards
- **Shuvit:** it spun 160 degrees and landed on 4 wheels but scored exactly 0%. My roll counter was adding phantom roll on a spinning, nose-up board. Now uses the true lean angle for tricks with no flip. Same brain, fixed check: 87%. (I changed the *check*, not the trick. It still needs height, the 180, 4 wheels down, fingers on, nothing illegal.)
- **Kickflip:** the 0% was honest. It was doing plain ollies and pocketing the height points. Now height pays only if it's also rotating.
- **Tried (`six1`):** one brain, six tricks: ollie, shuvit, kickflip, heelflip, manual, nose manual. Only the flips get imitation.
- **Predict:** manuals easy (>80%), kickflip 50%, heelflip worst since its searched attempts are poor.
- **Happened:** manual 99%, ollie 96%, nose manual 93%, shuvit 92% (full 3.1 rad spin), all in one brain. Both flips: 0%, decayed into plain ollies again. Manual prediction right, flips too optimistic.

### 10. Flip school + a grind rail
- **Why flips failed:** the first few degrees of roll earned almost nothing, and one botched flip cost the whole future. Fear again.
- **Tried:** pay for every new radian of roll in the right direction, forgive most of a flip bail, redo the searches. They now do full flips (6.5 and -6.2 rad) and a few brute-force heelflips even land by the strict rules.
- Built a thin **grind rail** that each world can place in front of itself. Trucks lock on top, wheels hang either side. Added "grind" as trick #7.
- **Predict:** heelflip first (better demos), 50%+. Grind 60%.

### 11. Progress check (`film_all.py`, `videos/progress/`)
- **Measured:** the four-trick brain on 1024 fresh worlds, flat ground, noise off: ollie 100%, manual 99.9%, nose manual 99.7%, shuvit 99.5%, carving without bailing 99.7%.
- **Not there yet:** kickflip, heelflip, grind, all 0% while still training.
- **Looked like:** the half-trained kickflip already goes all the way over and lands on its wheels, very low, with the hand scrambling after it. Doesn't count yet.

### 12. Kickflip autopsy
- **Looked at:** the searched kickflip, rule by rule (`experiments/flip_autopsy.py`). The flip is great: 59 mm, full 360, 4 wheels. The fingers end up 80 mm off to the side and never catch it.
- **Tried:** freezing the flick and searching only for the catch. 0 landed. Every flick comes out a bit different, so a pre-recorded catch can't work. Catching needs reacting.
- **Also noticed:** the learner was imitating the *missed catches* as well. Oops.
- **Now (`kick1`):** kickflips only. Copy the flick, learn the catch, get paid for fingers over the bolts in the second half of the flight.
- **Predict:** it lands some within 15 minutes, 70%+ by the end.
- **Happened:** the flip itself is done. From normal rolling: 6.2 rad of roll, 59 mm, 4 wheels down, 100% on every rule, except "finger back on the deck" at exactly 0%.
- **Looked like:** gorgeous. The deck graphic flashes past mid-flip, the board lands perfectly... and the hand hovers 8 cm above it, politely not touching.
- **Why:** my catch reward only checked sideways position. Same loophole as the original floating `steer` hand, and I walked right into it.
- **`kick2`:** catch distance is now 3D, and standing on the board after a flip pays more. **Predict:** quick, 80%+ in 10 minutes.
- **Happened:** **KICKFLIP.** 0 -> 67% in 8 minutes -> 98% after 28. Full 360, ~60 mm of air, caught on the deck. Prediction about right for once.

### 13. The queue
- Next up, unattended: heelflip school (same recipe), grind school (starts as a copy of the ollie skill), then merge everything into one brain (`merge_brains.py`: the student skates, the specialists coach), touch experiment, skatepark.
- **Predict:** heelflip 80%+, grind 70%, merged brain within a few % of the specialists.
- **Heelflip, happened (`heel1`):** 97% on every rule except height: 28 mm, rule says 34. It found a lazy low one. **`heel2`:** every extra mm pays.
- **Grind, happened (`grind1`):** hopped onto the rail, stopped dead 6 cm in and *parked there*, collecting points. 0%.
- **Looked like:** a hand proudly standing on a rail. `experiments/grind_autopsy.py`.
- **Why:** it landed with the back truck behind the rail's end, so the board was hooked. And parking paid fine.
- **Cute:** it taught itself to swing out and approach the rail from the side, like real skaters do.
- **`grind2`:** rail now starts beside the board, pop later, waxed rail (friction .08, my pick), points only while sliding. The success rule got stricter too: only sliding time counts.
- **Predict:** heelflip 90%, grind 60%.
- **Heelflip (`heel2`):** 0 -> 77%, climbing 1 mm at a time, not flat yet. `heel3` continues it.
- **Grind (`grind2`), happened:** **95% in 13 minutes.** Both trucks locked for 0.65 s, slides the whole rail, drops off onto 4 wheels. Better than predicted (60%).
- **Looked like:** rolls up beside the rail, hops on sideways, slides, plops off. An actual 50-50 grind.
- **Lesson:** the hand was never the problem, the rail was in the wrong place.
- **Heelflip (`heel3`):** 93% in training, 97.7% on 1024 fresh worlds with steady hands. 37 mm: lower than the kickflip, honest but not huge. Prediction (90%) about right.

### 14. One brain
- **Tried:** `merge_brains.py`. The student skates; whichever trick is called, that trick's specialist says what it would do, and the student copies.
- **Happened, after 6 minutes:** manual 100, ollie 99, kickflip 95, nose manual 95, shuvit 94, grind 90, heelflip 67.
- **Why heelflip lags:** it only clears the height rule by 3 mm, so small copying errors cost landings.
- **Final (30 min):** one brain, 1024 fresh worlds, steady hands: kickflip 99.8, manual 99.9, ollie 99.6, grind 99.5, nose manual 99.5, shuvit 98.4, heelflip 97.9.

### 15. Skatepark, first tries
- **Tried:** `build_plaza.py` (pencils, rail, ruler, painted manual pads, ramps and ledges) and `park_run.py`. A simple script steers and calls tricks. The brain never trained there.
- **Predict:** most runs land most tricks.
- **Happened:** typical run 3 of 8, nobody landed all. Reasons, found by measuring:
  - The kickflip peaks 13 cm earlier than I assumed and hardly moves forward in the air. My 15 mm bar was impossible, it's now a ruler lying flat. Jump distances are now measured (`where_is_the_jump.py`).
  - Too little run-up after the shuvit: it called the grind while still swerving, 10 cm off its lane. The park is longer now.
  - **Heelflip: 99% nose-first, ~1% tail-first** (`speed_and_stance.py`). After a shuvit you roll backwards, so it never worked in the park. The other six tricks don't care.
- **Now:** `heel4` practises both ways, then merge again. **Predict:** 90% both ways.
- **`heel4`:** tail-first heelflip learned quickly, both ways ~92% in training.
- **Park again:** longer run-ups took the grind from 5% to 86% of runs. But then I added a fair-play rule (a trick "over" something only counts if you're really over it) and most kickflips turned out to be *next to* the matchstick.
- **Why:** after some manuals the board crabs: points left, slides right, ignores the steering. The next jump knocks it loose. I first blamed tail-first steering, tested it (`can_it_steer.py`), and that was wrong: steady steering is fine both ways.
- **Why training missed it:** it always called the next trick within about a second.
- **`cruise2`:** long rides after tricks, both directions, steerable manuals. Then merge again (`merged2`). **Predict:** most runs go over the match.
- **Touch, version 1:** a fresh brain with no touch learned nothing in 13 min of plain RL (couldn't even stand on the board), so it would only have compared zeros. Stopped. Version 2: every fresh brain copies the same coach, only the senses differ.
- **`cruise2`:** worked. At the match it's now +-3 cm from centre (was +-46 cm). Manuals can be steered.
- **`merged2`:** heelflip 93% in the merged brain (was 80), both directions.
- **Park:** **30% of runs land all 8 tricks, typical run 7 of 8.** The flips are nearly automatic. Prediction (most go over the match): right, 80% of runs, nearly all the skaters who get that far.
- **Left:** pencil, shuvit and rail at the start. Letting every world try its own takeoff point and speed (`park_run.py --tune`).
- **Takeoff tuning:** ollies 5 cm later, kickflip 3-4 cm earlier, grind later, everything a bit slower. Tuned on one set of worlds, tested on new ones.
- **Happened:** **75% of 512 runs land all 8 tricks. Typical run: 8 of 8.** (23% while experimenting.)
- **Looked like:** over a pencil, shuvit, along the rail, wheelie through the purple pad, kickflip over a matchstick, nose wheelie, over three coloured pencils, heelflip to finish. 40 seconds without a stop. `videos/park/park.mp4`
- **Fine print:** the steering and "do this trick now" calls come from a simple script, not from the brain. The brain does all the actual skating, and never trained in the park.
- **Final brain (`merged2`), flat ground, 1024 fresh worlds:** manual 100, nose manual 99.7, kickflip 99.4, shuvit 99.4, ollie 99.3, grind 98.6, heelflip 98.5. Every filmed attempt landed, unpicked.

### 16. Does touch help?
- **Tried:** 15 fresh brains copy the same coach for the same time (`experiments/touch.py`). Vision: perfect, or 40 ms late and noisy. Fingertips: numb, yes/no contact, or full (force + where).
- **Predict:** big help with limited vision, almost none with perfect vision.
- **Happened (3 seeds, 1,024 tries each, average landed over 5 tricks):** limited vision: numb 40%, yes/no 45%, full 59%. Perfect vision: 99% numb, 99% full. Prediction held.
- **Per trick, limited vision, numb / yes-no / full:** ollie 40 / 43 / 60, shuvit 34 / 42 / 63, kickflip 35 / 41 / 52, manual 67 / 74 / 85, grind 23 / 26 / 37.
- **How sure:** full beat numb in all 3 seeds, but by 32, 9 and 19 points, so seed 0 flattered it. Halfway through training, seed 1 even had numb ahead (53 vs 46). Yes/no contact is a small gain (3 seeds, +9, +6, +1): could be luck.
- **Catch:** this is learning by copying a coach with perfect senses, not learning from scratch. And even full touch doesn't replace good vision (59 vs 99).

### 17. Oops: the touch test was leaky
- **Found:** while preparing the next step. "Full touch" reported where the finger was touched *measured on the board* (`tricks_env.py`, `cop`), plus whether the pad was on the deck's top side. A real fingertip can't know that. It's a live, perfect peek at the board, exactly what "limited vision" should take away. Also, board heading and rail position were never blurred, for anyone.
- **So:** don't trust the "full touch" numbers in #16. They need a rerun with honest fingertips.
- **Fix:** `real_senses.py`. Pads feel contact, force and contact spot in their own frame. Everything seen is 40 ms late and noisy, heading and rail included.

### 18. Limited vision + touch for the main brain
- **Why:** closest step to a real hand with a camera.
- **How:** the student gets 0.16 s of memory, starts as a copy of the main brain, and learns to guess where the board is now; the main brain (perfect vision) coaches.
- **Predict:** the old brain falls apart with limited vision (<20%). The new one gets manuals, ollie and shuvit above 90%, flips and grind 70-90%. Memory matters more than touch.
- **Happened (1,024 fresh worlds per trick, new seed):** old brain with limited vision 13% (manuals only). New brain **97%**: ollie 96, shuvit 98, kickflip 97, heelflip 97, manual 99, nose manual 99, grind 96. 30 min of training. Far better than I predicted.
- **Park, limited vision:** 54% of 512 runs land all 8 (77% for the old brain with perfect vision, same test). Typical run 8 of 8. Weak spots: the first ollie (80%) and the nose manual, which drifts off its pad (79%). The steering script still sees perfectly.
- **Looked like:** the same skater, slightly twitchier. In the unpicked clips (`videos/felt/`) the grind and the shuvit missed; the other six were fine.

### 19. Does touch help? (honest rerun of #16)
- **Tried:** 12 brains, all limited vision: numb or touch, with or without memory, 3 seeds, 500 iterations each.
- **Happened (average of 7 tricks):** no memory: numb 93.0, touch 94.8 (touch ahead by 1.6, 3.2, 0.6). Memory: numb 90.0, touch 94.8 (ahead by 9.7, 2.4, 2.2).
- **So:** touch helps a little: 6 wins out of 6, but only about 2-5 points. Nothing like the +19 of the leaky test.
- **Wrong about:** memory. I said it would matter more than touch. It did nothing for brains with touch, and numb ones did slightly worse with it.
- **Not comparable with #16:** these start as copies of the main brain, not from scratch. So this says touch helps *cope* with limited vision; learning from scratch is still untested.
