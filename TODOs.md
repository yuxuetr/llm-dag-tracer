# TODOs: llm-dag-tracer

**Current direction** — [Project rules](AGENTS.md). Prioritize accuracy of
generative model verification, then completeness and breadth.

[P928](#p928--replay-an-independent-fp32-reduction) — **1/1 tasks complete** (T1179).
[P927](#p927--require-an-observed-folded-trace) — **1/1 tasks complete** (T1178).
[P917–P926](#p917p926-design-and-acceptance) — **10/10 tasks complete** (T1168–T1177).
[P912–P916](#p912p916-design-and-acceptance) — **5/5 tasks complete** (T1163–T1167).
[P909–P911](#p909p911-design-and-acceptance) — **3/3 tasks complete** (T1160–T1162).
[P905–P908](#p905p908-design-and-acceptance) — **4/4 tasks complete** (T1156–T1159).
[P901–P904](#p901p904-design-and-acceptance) — **4/4 tasks complete** (T1152–T1155).
[P898–P900](#p898p900-design-and-acceptance) — **3/3 tasks complete** (T1149–T1151).
[P894–P897](#p894p897-design-and-acceptance) — **4/4 tasks complete** (T1145–T1148).
[P890–P893](#p890p893-design-and-acceptance) — **4/4 tasks complete** (T1141–T1144).
[P883–P889](#p883p889-design-and-acceptance) — **7/7 tasks complete** (T1134–T1140).
[P882](#p882--check-direct-fp16-rounding) — **1/1 tasks complete** (T1133).
[P881](#p881--separate-query-1383-rejections) — **1/1 tasks complete** (T1132).
[P876–P880](#p876p880-design-and-acceptance) — **5/5 tasks complete** (T1127–T1131).

[P868–P872](#p868p872-design-and-acceptance) — **5/5 tasks complete** (T1119–T1123).
[P873](#p873--match-single-row-shared-operands) — **1/1 tasks complete** (T1124, CI follow-up).
[P874](#p874--recompute-fp64-routing-margins) — **1/1 tasks complete** (T1125, CI follow-up).
[P875](#p875--diagnose-full-router-ambiguity-across-hosts) — **1/1 tasks complete** (T1126, CI follow-up).


[P863–P867](#p863p867-design-and-acceptance) — **5/5 tasks complete** (T1114–T1118).


[P858–P862](#p858p862-design-and-acceptance) — **5/5 tasks complete** (T1109–T1113).


[P853–P857](#p853p857-design-and-acceptance) — **5/5 tasks complete** (T1104–T1108).


[P848–P852](#p848p852-design-and-acceptance) — **5/5 tasks complete** (T1099–T1103).


[P843–P847](#p843p847-design-and-acceptance) — **5/5 tasks complete** (T1094–T1098).


[P838–P842](#p838p842-design-and-acceptance) — **5/5 tasks complete** (T1089–T1093).


[P833–P837](#p833p837-design-and-acceptance) — **5/5 tasks complete** (T1084–T1088).


[P828–P832](#p828p832-design-and-acceptance) — **5/5 tasks complete** (T1079–T1083).


[P823–P827](#p823p827-design-and-acceptance) — **5/5 tasks complete** (T1074–T1078).


[P818–P822](#p818p822-design-and-acceptance) — **5/5 tasks complete** (T1069–T1073).


[P813–P817](#p813p817-design-and-acceptance) — **5/5 tasks complete** (T1064–T1068).


[P808–P812](#p808p812-design-and-acceptance) — **5/5 tasks complete** (T1059–T1063).


[P803–P807](#p803p807-design-and-acceptance) — **5/5 tasks complete** (T1054–T1058).


[P798–P802](#p798p802-design-and-acceptance) — **5/5 tasks complete** (T1049–T1053).


[P797](#p797--handle-masked-and-underfilled-index-selections) — **1/1 tasks complete** (T1048).


[P792–P796](#p792p796-design-and-acceptance) — **5/5 tasks complete** (T1043–T1047).


[P787–P791](#p787p791-design-and-acceptance) — **5/5 tasks complete** (T1038–T1042).


[P786](#p786--verify-warm-up-routing) — **1/1 tasks complete** (T1037).

[P781–P785](#p781p785-design-and-acceptance) — **5/5 tasks complete** (T1032–T1036).

[P780](#p780--scope-router-cutoffs-to-valid-queries) — **1/1 tasks complete** (T1031).

[P775–P779](#p775p779-design-and-acceptance) — **5/5 tasks complete** (T1026–T1030).

[P770–P774](#p770p774-design-and-acceptance) — **5/5 tasks complete** (T1021–T1025).

[P764–P768](#p764p768-design-and-acceptance) — **5/5 tasks complete** (T1015–T1019).

[P769](#p769--honor-the-explicit-v32-mlp-schedule) — **1/1 tasks complete** (T1020, before T1019).

[P758–P762](#p758p762-design-and-acceptance) — **5/5 tasks complete** (T1009–T1013).

[P763](#p763--require-integer-mla-dimensions-and-index-settings) — **1/1 tasks complete** (T1014, before T1013).

[P752–P756](#p752p756-design-and-acceptance) — **5/5 tasks complete** (T1003–T1007).

[P757](#p757--check-the-combined-mla-head-width) — **1/1 tasks complete** (T1008, before T1007).

[P751](#p751--check-the-v32-index-cutoff) — **1/1 tasks complete** (T1002).

[P746–P750](#p746p750-design-and-acceptance) — **5/5 tasks complete** (T997–T1001).

[P740–P744](#p740p744-design-and-acceptance) — **5/5 tasks complete** (T991–T995).

[P745](#p745--check-the-mla-latent-input-before-projection) — **1/1 tasks complete** (T996, before T995).

[P734–P738](#p734p738-design-and-acceptance) — **5/5 tasks complete** (T985–T989).

[P739](#p739--restore-implicit-parent-decode-positions) — **1/1 tasks complete** (T990, before T986).

[P733](#p733--verify-the-frequency-source-on-split-half-paths) — **1/1 tasks complete** (T984).

[P728–P732](#p728p732-design-and-acceptance) — **5/5 tasks complete** (T979–T983).

[P727](#p727--isolate-llama-3-phase-rounding-at-high-positions) — **1/1 tasks complete** (T978).

[P726](#p726--verify-the-remaining-causal-score-scales) — **1/1 tasks complete** (T977).

[P721–P725](#p721p725-design-and-acceptance) — **5/5 tasks complete** (T972–T976).

[P720](#p720--check-dense-attention-score-scales) — **1/1 tasks complete** (T971).

[P715–P719](#p715p719-design-and-acceptance) — **5/5 tasks complete** (T966–T970).

[P714](#p714--verify-live-rotary-angles) — **1/1 tasks complete** (T965).

[P713](#p713--extend-per-row-mask-checks-to-unpadded-exports) — **1/1 tasks complete** (T964).

[P708–P712](#p708p712-design-and-acceptance) — **5/5 tasks complete** (T959–T963).

[P707](#p707--check-batch-positions-at-native-handoff) — **1/1 tasks complete** (T958).

[P702–P706](#p702p706-design-and-acceptance) — **5/5 tasks complete** (T953–T957).

[P700–P701](#p700p701-design-and-acceptance) — **2/2 tasks complete** (T951–T952).

[P695–P699](#p695p699-design-and-acceptance) — **5/5 tasks complete** (T946–T950).

[P694](#p694--verify-native-cache-retention) — **1/1 tasks complete** (T945).

[P689–P693](#p689p693-design-and-acceptance) — **5/5 tasks complete** (T940–T944).

[P684–P688](#p684p688-design-and-acceptance) — **5/5 tasks complete** (T935–T939).

[P679–P683](#p679p683-design-and-acceptance) — **5/5 tasks complete** (T930–T934).

[P678](#p678--check-expanded-mla-keys) — **1/1 tasks complete** (T929).

[P673–P677](#p673p677-design-and-acceptance) — **5/5 tasks complete** (T924–T928).

[P672](#p672--verify-the-softmax-input) — **1/1 tasks complete** (T923).

[P670–P671](#p670p671-design-and-acceptance) — **2/2 tasks complete** (T921–T922).

[P665–P669](#p665p669-design-and-acceptance) — **5/5 tasks complete** (T916–T920).

[P664](#p664--extend-the-fp64-attention-reference) — **1/1 tasks complete** (T915).

[P659–P663](#p659p663-design-and-acceptance) — **5/5 tasks complete** (T910–T914).

[P658](#p658--check-decoder-output-projections) — **1/1 tasks complete** (T909).

[P653–P657](#p653p657-design-and-acceptance) — **5/5 tasks complete** (T904–T908).

[P652](#p652--check-live-qwen2-rotary-views) — **1/1 tasks complete** (T903).

[P647–P651](#p647p651-design-and-acceptance) — **5/5 tasks complete** (T898–T902).

[P646](#p646--bind-bias-operands-to-registered-parameters) — **1/1 tasks complete** (T897).

[P642–P645](#p642p645-design-and-acceptance) — **4/4 tasks complete** (T893–T896).

[P641](#p641--verify-explicit-binary-calls) — **1/1 tasks complete** (T892).

[P637–P640](#p637p640-design-and-acceptance) — **4/4 tasks complete** (T888–T891).

[P636](#p636--check-direct-layer-map-queries) — **1/1 tasks complete** (T887).

[P635](#p635--verify-public-request-and-logits-ports) — **1/1 tasks complete** (T886).

[P631–P634](#p631p634-design-and-acceptance) — **4/4 tasks complete** (T882–T885).

[P626–P629](#p626p629-design-and-acceptance) — **4/4 tasks complete** (T877–T880).

[P630](#p630--reject-duplicate-expert-declarations) — **1/1 tasks complete** (T881).

[P618–P622](#p618p622-design-and-acceptance) — **5/5 tasks complete** (T869–T873).

[P623](#p623--recheck-compute-coverage-and-mac-evidence) — **1/1 tasks complete** (T874).

[P624](#p624--verify-activation-byte-totals) — **1/1 tasks complete** (T875).

[P625](#p625--bind-public-compute-to-the-captured-trace) — **1/1 tasks complete** (T876).

[P612–P616](#p612p616-design-and-acceptance) — **5/5 tasks complete** (T863–T867).

[P617](#p617--check-attention-settings-in-sparse-references) — **1/1 tasks complete** (T868).

[P605–P609](#p605p609-design-and-acceptance) — **5/5 tasks complete** (T856–T860).

[P610](#p610--check-odd-partial-rotary-dimensions) — **1/1 tasks complete** (T861).

[P611](#p611--verify-greedy-scores-after-eos-suppression) — **1/1 tasks complete** (T862).

[P599–P603](#p599p603-design-and-acceptance) — **5/5 tasks complete** (T850–T854).

[P604](#p604--check-the-request-metadata-used-in-trace-comparisons) — **1/1 tasks complete** (T855).

[P592–P596](#p592p596-design-and-acceptance) — **5/5 tasks complete** (T843–T847).

[P597](#p597--correct-recurrentgemma-parameter-roles) — **1/1 tasks complete** (T848).

[P598](#p598--require-supported-defaults-in-locked-replay) — **1/1 tasks complete** (T849).

[P585–P589](#p585p589-design-and-acceptance) — **5/5 tasks complete** (T836–T840).

[P590](#p590--require-connected-bias-operands) — **1/1 tasks complete** (T841).

[P591](#p591--read-native-recurrentgemma-state-in-the-matrix) — **1/1 tasks complete** (T842).

[P579–P583](#p579p583-design-and-acceptance) — **5/5 tasks complete** (T830–T834).

[P584](#p584--restore-decode-for-recurrent-only-recurrentgemma) — **1/1 tasks complete** (T835).

[P578](#p578--check-recurrentgemma-final-normalization-and-capped-logits) — **1/1 tasks complete** (T829).

[P573–P577](#p573p577-design-and-acceptance) — **5/5 tasks complete** (T824–T828).

[P568–P572](#p568p572-design-and-acceptance) — **5/5 tasks complete** (T819–T823).

[P567](#p567--bind-rwkv-output-measurements-to-the-decode-request) — **1/1 tasks complete** (T818).

[P562–P566](#p562p566-design-and-acceptance) — **5/5 tasks complete** (T813–T817).

[P561](#p561--bind-checkpoint-matches-to-the-archived-inventory) — **1/1 tasks complete** (T812).

[T811 results](calibration/verification.md#t811-results) — The 291-pointer review
now has three quantized layout observations, one synthetic conversion
and 14 unresolved parallelism declarations. See [the limits of the CPU experiment](calibration/verification.md#t810-results).

[P556–P560](#p556p560-design-and-acceptance) — **5/5 tasks complete** (T807–T811).

[P555](#p555--reject-inconsistent-in-place-clipping) — **1/1 tasks complete** (T806).

[P551–P554](#p551p554-design-and-acceptance) — **4/4 tasks complete** (T802–T805).

[T805 results](calibration/verification.md#t805-results) — Three inference links and nine
retained inputs across nine releases. 18 declarations remain across
14 releases. See the [next priorities](calibration/verification.md#priorities-after-t805).

[P550](#p550--reject-reversed-olmo-qkv-limits) — **1/1 tasks complete** (T801).

[P546–P549](#p546p549-design-and-acceptance) — **4/4 tasks complete** (T797–T800).
[T800 results](calibration/verification.md#t800-results) — Six inputs classified on Falcon-40B
and DeepSeek V2 Lite. 30 remain across 20 releases. See the
[next priorities](calibration/verification.md#priorities-after-t800).

[P541–P545](#p541p545-design-and-acceptance) — **5/5 tasks complete** (T792–T796).
[T796 results](calibration/verification.md#t796-results) — 12 inputs classified on Bamba,
Nemotron H and Zamba. 36 remain across 21 releases. The next priorities
are [Falcon-40B and DeepSeek V2 Lite](calibration/verification.md#remaining-priorities).

[P537–P540](#p537p540-design-and-acceptance) — **4/4 tasks complete** (T788–T791).
[T791 results](calibration/verification.md#t791-results) — 22 declarations classified
across six releases, including two Granite inference switches. The
remaining 48 span 24 releases. The 476 open matrix cells are unchanged.

[P533–P536](#p533p536-design-and-acceptance) — **4/4 tasks complete** (T784–T787).
[T787 results](calibration/verification.md#t787-results) — 40 declarations classified
across six releases, including four inference links. The remaining 70
span 30 releases. The 476 open matrix cells are unchanged.

[P528–P532](#p528p532-design-and-acceptance) — **5/5 tasks complete** (T779–T783).
[T783 results](calibration/verification.md#t783-results) — 72 more declarations classified
across 23 releases. Of 291 inputs, 110 remain unresolved across 36 releases.
Only 15 new links concern exercised decisions, including four for prefill.
See the [scope definitions](README.md#per-release-field-verification).

[P523–P527](#p523p527-design-and-acceptance) — **5/5 tasks complete** (T774–T778).
[T778 results](calibration/verification.md#t778-results) — Of the original
291 declarations, 70 gained inference links, 39 were inactive, stored
or overridden and 182 remain unresolved across 46 releases. Both matrices
matched T773. See the [review command](README.md#per-release-field-verification).

[P507–P522](#p507p522-design-and-acceptance) — **16/16 tasks complete** (T758–T773).
[T773 results](calibration/verification.md#t773-results) — All 5,995 native
cells reproduced, with 476 still open. Separate configuration checks
leave 291 raw leaves for review. Additional requests verified 142/143.

[P488–P506](#p488p506-design-and-acceptance) — **19/19 tasks complete** (T739–T757).
Track the [538 original checks on 69 pinned models](#per-model-worklist). **476 remain open** per build.
[T757 results](calibration/verification.md#t757-results) — 52 verified, 10 proven inactive and no new gaps.

[P476–P487](#p476p487-design-and-acceptance) — **12/12 tasks complete** (T727–T738).
See the [final matrix audit and open evidence gaps](calibration/verification.md#t738-results)
and [offline field queries](README.md#per-release-field-verification).

[P452–P475](#p452p475-design-and-acceptance) — **24/24 tasks complete** (T703–T726).
See the [final audit and unresolved native cases](calibration/verification.md#t726-results).

[P436–P451](#p436--verify-resolved-model-classes) — **16/16 tasks complete** (T687–T702).
See the [archive replay and acceptance checks](#archive-replay-and-acceptance-checks).

[P424–P435](#p424--reject-encoder-decode) — **12/12 tasks complete** (T675–T686).
See the [design and acceptance checks](calibration/verification.md#p424p435-decode-integrity-and-t5-verification).

[P416–P423](#p416--bound-learned-decoder-positions) — **8/8 tasks complete** (T667–T674).
See the [design and acceptance checks](calibration/verification.md#p416p423-decoder-evidence-and-position-limits).

[P408–P415](#p408--verify-deepseek-v2-complex-rope) — **8/8 tasks complete** (T659–T666).
See the [design and acceptance checks](calibration/verification.md#p408p415-mla-rotation-and-decoder-attention).

[P404–P407](#p404--verify-whisper-cross-attention-prefill) — **4/4 tasks complete** (T655–T658).
See the [design and acceptance checks](calibration/verification.md#p404p407-whisper-cross-attention-verification).

[P396–P403](#p396--verify-mla-query-layout) — **8/8 tasks complete** (T647–T654).
See the [design and acceptance checks](calibration/verification.md#p396p403-attention-axes-and-generation-evidence).

[P392–P395](#p392--verify-retained-mla-cache) — **4/4 tasks complete** (T643–T646).
See the [design and acceptance checks](calibration/verification.md#p392p395-decoder-cache-handoffs).

[P387–P391](#p387--verify-rwkv-row-isolation) — **5/5 tasks complete** (T638–T642).
See the [design and acceptance checks](calibration/verification.md#p387p391-batched-generation-verification).

[P380–P386](#p380--verify-stable-audio-conditioning-paths) — **7/7 tasks complete** (T631–T637).
See the [design and acceptance checks](calibration/verification.md#p380p386-generative-conditioning-and-generation-checks).

[P379](#p379--check-stable-audio-input-dimensions) — **1/1 tasks complete** (T630).
See the [design and acceptance checks](calibration/verification.md#p379-stable-audio-effective-input-dimensions).

[P376–P378](#p376--verify-wan-image-conditioning-paths) — **3/3 tasks complete** (T627–T629).
See the [design and acceptance checks](calibration/verification.md#p376p378-conditioning-paths-and-numerical-controls).

[P372–P375](#p372--locate-rwkv-decode-divergence) — **4/4 tasks complete** (T623–T626).
See the [design and acceptance checks](calibration/verification.md#p372p375-recurrent-and-diffusion-numerical-coverage).

[P369–P371](#p369--restore-pixart-size-inputs) — **3/3 tasks complete** (T620–T622).
See the [design and acceptance checks](calibration/verification.md#p369p371-pixart-size-conditioning).

[P367–P368](#p367--verify-pixart-conditioning) — **2/2 tasks complete** (T618–T619).
See the [design and acceptance checks](calibration/verification.md#p367p368-pixart-numerical-verification).

[P364–P366](#p364--check-packed-visual-patches) — **3/3 tasks complete** (T615–T617).
See the [design and acceptance checks](calibration/verification.md#p364p366-visual-encoder-numerical-verification).

[P363](#p363--verify-multimodal-numerics) — **1/1 tasks complete** (T614).
See the [design and acceptance checks](calibration/verification.md#p363-multimodal-numerical-verification).

[P358–P362](#p358--verify-grouped-attention-numerics) — **5/5 tasks complete** (T609–T613).
See the [design and acceptance checks](calibration/verification.md#p358p362-attention-numerical-verification).

[P352–P357](#p352--verify-selective-scan-numerics) — **6/6 tasks complete** (T603–T608).
See the [design and acceptance checks](calibration/verification.md#p352p357-recurrent-numerical-verification).

[P344–P351](#p344--replay-recurrent-mutations) — **8/8 tasks complete** (T595–T602).
See the [design and acceptance checks](calibration/verification.md#p344p351-recurrent-arithmetic-and-state-verification).

[P337–P343](#p337--replay-residual-mutations) — **7/7 tasks complete** (T588–T594).
See the [design and acceptance checks](calibration/verification.md#p337p343-generative-residual-and-embedding-verification).

[P309–P336](#p309--replay-normalization-mutations) — **28/28 tasks complete** (T560–T587).
See the [design and acceptance checks](calibration/verification.md#p309p336-generative-normalization-and-verification-depth).

[P287–P308](#p287--replay-attention-mutations) — **22/22 tasks complete** (T538–T559).
See the [design and acceptance checks](calibration/verification.md#p287p308-generative-attention-and-execution-verification).

[P263–P286](#p263--verify-split-half-rotation) — **24/24 tasks complete** (T514–T537).
See the [design and acceptance checks](calibration/verification.md#p263p286-rotary-and-generative-verification).

[P236–P262](#p236--verify-sdpa-scales) — **27/27 tasks complete** (T487–T513).
See the [design and acceptance checks](calibration/verification.md#p236p262-generative-operator-and-architecture-verification).

[P220–P235](#p220--bind-xlstm-operand-roles) — **16/16 tasks complete** (T471–T486).
See the [design and acceptance checks](calibration/verification.md#p220p235-generative-graph-and-field-verification).

[P216–P219](#p216--verify-mamba-mixer-ownership) — **4/4 tasks complete** (T467–T470).
See the [design and acceptance checks](calibration/verification.md#p216p219-recurrent-parameter-ownership).

[P210–P215](#p210--verify-native-xlstm-inventory) — **6/6 tasks complete** (T461–T466).
See the [design and acceptance checks](calibration/verification.md#p210p215-recurrent-paths-and-generative-field-coverage).

[P200–P209](#p200--verify-standard-cache-ports) — **10/10 tasks complete** (T451–T460).
See the [design and acceptance checks](calibration/verification.md#p200p209-decode-caches-and-independent-evidence).

[P197–P199](#p197--verify-causal-prefill) — **3/3 tasks complete** (T448–T450).
See the [design and acceptance checks](calibration/verification.md#p197p199-causal-text-verification).

[P193–P196](#p193--verify-fixed-speech-encoders) — **4/4 tasks complete** (T444–T447).
See the [design and acceptance checks](calibration/verification.md#p193p196-speech-evidence-verification).

[P183–P192](#p183--verify-indexed-attention-scores) — **10/10 tasks complete** (T434–T443).
See the [design and acceptance checks](calibration/verification.md#p183p192-generative-architecture-verification).

[P180–P182](#p180--verify-indexed-token-selection) — **3/3 tasks complete** (T431–T433).
See the [design and acceptance checks](calibration/verification.md#p180p182-indexed-attention-masks-and-compaction).

[P177–P179](#p177--check-pinned-index-sizes) — **3/3 tasks complete** (T428–T430).
See the [design and acceptance checks](calibration/verification.md#p177p179-deepseek-fp8-release-verification).

[P174–P176](#p174--verify-qwen3-next-predictor-storage) — **3/3 tasks complete** (T425–T427).
See the [design and acceptance checks](calibration/verification.md#p174p176-qwen3-next-release-verification).

[P171–P173](#p171--verify-zamba-shared-storage) — **3/3 tasks complete** (T422–T424).
See the [design and acceptance checks](calibration/verification.md#p171p173-zamba-and-dots1-verification).

[P168–P170](#p168--verify-mixtral-expert-storage) — **3/3 tasks complete** (T419–T421).
See the [design and acceptance checks](calibration/verification.md#p168p170-mixtral-and-granite-release-verification).

[P164–P167](#p164--verify-qwen15-moe-and-olmoe) — **4/4 tasks complete** (T415–T418).
See the [design and acceptance checks](calibration/verification.md#p164p167-moe-release-layouts).

[P156–P163](#p156--audit-remaining-release-indexes) — **8/8 tasks complete** (T407–T414).
See the [design and acceptance checks](calibration/verification.md#p156p163-release-evidence-and-coverage).

[P153–P155](#p153--check-the-openelm-decoder-path) — **3/3 tasks complete** (T404–T406).
See the [design and acceptance checks](calibration/verification.md#p153p155-decoder-paths-and-single-file-checkpoints).

[P135–P152](#p135--correct-recurrent-decode) — **18/18 tasks complete** (T386–T403).
See the [design and acceptance checks](calibration/verification.md#p135p152-generative-model-verification).

| Order | Priority | Tasks | Outcome |
| --- | --- | --- | --- |
| 1 | P0 | T386–T389 | Correct and verify single-token generation |
| 2 | P0 | T390–T394 | Trace recurrent and convolutional state updates |
| 3 | P1 | T395–T397 | Expand independent parameter and configuration evidence |
| 4 | P1 | T398–T400 | Exercise the six unresolved releases |
| 5 | P2 | T401–T403 | Reconcile operator gaps, diagnostics and both installations |

[P131–P134](#p131--check-hybrid-attention-schedules) — **5/5 tasks complete** (T381–T385).
See the [hybrid design and checks](calibration/verification.md#p131p134-hybrid-attention-verification).

[P130](#p130--verify-indexed-cache-reports) — **1/1 tasks complete** (T380).
See the [strict replay design](calibration/verification.md#p130-verify-indexed-decode-reports-offline).

[P126–P129](#p126--restore-indexed-mla-history) — **5/5 tasks complete** (T375–T379).
See the [design and checks](calibration/verification.md#p126p129-indexed-mla-and-packed-attention).

[P123–P125](#p123--verify-the-remaining-decoder-masks) — **4/4 tasks complete** (T371–T374).
See the [design and checks](calibration/verification.md#p123p125-decoder-attention-evidence).

[P113–P122](#p113--correct-parameter-attribution) are complete.
**25/25 tasks complete** (T346–T370). Check ownership and reject
incorrect breakdowns and attention labels even when
totals match. See the [design and acceptance checks](calibration/verification.md#p113p122-parameter-accuracy-and-independent-evidence)
and [six-model source review](calibration/verification.md#p119-sources-for-the-six-unresolved-releases).

| Priority | Tasks | Outcome |
| --- | --- | --- |
| P0 | T346–T352 | Verify parameter ownership, layer semantics and report-to-graph correspondence |
| P0 | T353–T356 | Check projection geometry, attention behavior, routing and active parameters |
| P1 | T357–T358 | Expand paired header evidence for dense and MLA models |
| P0 | T359–T365 | Cross-check six unresolved releases against independent implementations |
| P1 | T366–T369 | Verify multimodal and diffusion boundaries and additional arithmetic |
| P0 | T370 | Qualify both builds against P112 and account for all remaining gaps |

**Previous work**

[P105–P112](#p105--audit-checkpoint-evidence-in-the-strict-cohort) cover
checkpoint evidence, layer order, cache growth, six unresolved releases,
operator arithmetic, multimodal parents and two-build qualification.
**16/16 tasks complete** (T330–T345). See the
[design](calibration/verification.md#p105p112-verification-depth).

[P104](#p104--compare-untested-configuration-keys) is complete (**4/4**).
The [T329 results](calibration/verification.md#t329-results) cover
**1,063** matches, **599** positions without a comparable reference
and **4** inactive controls across the original 1,666 positions.
The unused Qwen3-Coder shared width remains unscored.

[P94–P103](#p94--verify-deepseek-v41-flash-from-official-sources)
are complete (**22/22**). The [T325 qualification](calibration/verification.md#t325-results)
retains **69/75** strict public passes. Six additional inventories have
separate evidence. All 179 original paths retain partial compute coverage.
Verify new architectures from papers, first-party code and model
repositories even when Transformers has no built-in mapping.

| Order | Priority | Tasks | Deliverable |
| --- | --- | --- | --- |
| 1 | P0 | T304–T310 | DeepSeek-V4.1-Flash configuration, cache ownership, MoE, Engram, vision and DSpark |
| 2 | P0 | T311–T312 | Real sharded headers and mixed-precision storage checks |
| 3 | P0 | T313–T314 | Phi-3.5-MoE task identity and LongRoPE |
| 4 | P1 | T315–T321 | DeepSeek-OCR, Unlimited-SVG, xLSTM-7b and OpenELM-270M |
| 5 | P1 | T322–T324 | Evidence gaps and operator arithmetic |
| 6 | Final | T325 | Two-build qualification with the original strict denominator |

**Baseline** — [P89–P93](#p89--verify-lfm2-feed-forward-widths)
are complete. The two builds agree on 1,059 comparable fields. All
18 routed expansion models have measured expert widths.
See the [P93 results](calibration/verification.md#p93-integrated-verification)
and [six remaining public inputs](calibration/verification.md#six-remaining-public-inputs).
The [second expansion](calibration/verification.md#p73-generative-cohort)
reached 100 non-gated generative candidates across 53 families. Of the
75 new non-gated candidates, 69 passed strict two-mode verification.
The original 25 have different scopes. One gated repository remains excluded.

## v0.1: Core Meta-Tracer, Graph IR & Model Explorer Export (Completed)

- [x] **T1** *(DONE)*: Initialize repository scaffold, `pyproject.toml`, and `uv` Python 3.12 environment (`torch`, `transformers`, `pydantic`, `pytest`) — `torch 2.15.0`, `transformers 5.26.0`, `pydantic 2.14.4`
- [x] **T2** *(DONE)*: Implement versioned `GraphIR` Pydantic schema (`schema.py`) and schema validation tests — 2/2 tests passed, ruff clean
- [x] **T3** *(DONE)*: Implement zero-weight config loader, `init_params_on_meta`, representative layer folding, and Prefill/Decode/Multimodal wrappers (`meta_loader.py`) — 5/5 tests passed, exact param parity on Qwen2/Gemma3/DeepSeek-V3/SigLIP
- [x] **T4** *(DONE)*: Implement FX tracer (`torch.export` + `draft_export` fallback) with exact per-op `inputs[]`/`outputs[]` shape extraction and `module`/`aten` granularity (`tracer.py`) — 6/6 multi-architecture tests passed, ruff clean
- [x] **T5** *(DONE)*: Implement `GraphIR` JSON + `Model Explorer` `GraphCollection` JSON exporters, PyO3-friendly public API, and CLI (`exporter.py`, `__init__.py`, `cli.py`) — 16/16 tests passed, ruff clean
- [x] **T6** *(DONE)*: Run comprehensive unit tests (GQA, MoE, Hybrid Sliding/Full, Decode KV Cache, Multimodal) and real Hugging Face config end-to-end verification — 16/16 offline tests + 6 live HF repos verified (`Qwen2.5-7B`, `Qwen3-30B-A3B`, `Qwen3.5-2B`, `Qwen2.5-VL-7B`, `DeepSeek-V3 671B`, `SigLIP-SO400M`)

## v0.2: Edge-Case Hardening & PyO3 Contract Readiness

- [x] **T7** *(DONE)*: Support hybrid linear-attention / SSM Decode cache (`Qwen3.5` GatedDeltaNet) — updated `meta_loader.py` (`DynamicCache(config=traced_cfg)`, explicit KV/conv/recurrent state slots + clone-on-bind) and verified on offline config + live `Qwen/Qwen3.5-2B --mode decode` (`288 ops`, `export_non_strict`, 0 warnings)
- [x] **T8** *(DONE)*: Support DeepSeek-V3 MLA compressed-latent Decode cache — fixed MLA cache slots to `[B, 1, cache_len, kv_lora_rank]` (`past_kv_latent_i`) and `[B, 1, cache_len, qk_rope_head_dim]` (`past_k_rope_i`) in `meta_loader.py`, verified on offline config + live `deepseek-ai/DeepSeek-V3 --mode decode` (`671.03B`, `272 ops`, `export_non_strict`, 0 warnings)
- [x] **T9** *(DONE)*: Support dynamic-resolution NaViT Vision towers (`Qwen2.5-VL` / `Qwen3-VL` / `Qwen3.5`) — added `NaViTVisionWrapper` with `_StaticCuSeqlens` + `fullatt_block_indexes` folding + `Conv3d` leaf collapse; verified on offline configs + live `Qwen/Qwen2.5-VL-7B-Instruct --component vision` (`676.55M`, `181 ops`, `export_non_strict`, 0 warnings, 0 `-1` dims) and `Qwen/Qwen3.5-2B --component vision` (`331.42M`, `77 ops`)
- [x] **T10** *(DONE)*: Capture `quantization_config` metadata and quantized storage size estimate — added `QuantizationInfo`, `ModelMetadata.quantization`, and `GraphSummary.estimated_quantized_param_bytes`, surfaced in CLI & Model Explorer root attributes; verified on unit tests + live `deepseek-ai/DeepSeek-V3` (`fp8 (e4m3, 8-bit, block=[128, 128], act=dynamic) | est. 626.67 GiB`)
- [x] **T11** *(DONE)*: Add PyO3 / Rust consumer contract APIs (`extract_from_config_json` & `schema` CLI) — added `load_config_json`, `extract_from_config_json`, `graph_ir_json_schema`, `llm-dag-tracer schema [-o PATH] [--compact]`, and Rust/PyO3 documentation in `README.md`; 23/23 tests passed, ruff clean
- [x] **T12** *(DONE)*: Add per-op static FLOPs / activation memory accounting and Model Explorer `NodeData` heatmap export — added exact `flops`/`activation_bytes` per `OpNode` (`nn.Linear`, `mm`/`addmm`/`bmm`/`matmul`, `sdpa`, `nn.Conv1d/2d/3d`) with layer-folded `full_flops` parity, plus `to_model_explorer_node_data*` and `--with-node-data` CLI export (`node_data_flops.json`, `node_data_activation_bytes.json`); 25/25 tests passed, ruff clean

## v0.3: Quality Gate, Release & Downstream Integration

- [x] **T13** *(DONE)*: Pass full quality gate (`pytest` 25/25, `ruff check` 0 errors, 12/12 live HF smoke cases covering GQA/MoE/MLA/GDN/VLM Prefill+Decode+Vision all passing via `export_non_strict` with 0 `-1` dims), bump version to `0.2.0`, merge `feat/v1-meta-dag-tracer` into `main`, and tag `v0.2.0`
- [x] **T14** *(DONE)*: Validate Rust/PyO3 FFI consumer integration against exported `GraphIR` JSON Schema — added `rust/` (`llm-dag-tracer-rs`, pure-Rust `serde` + `#[serde(deny_unknown_fields)]` schema compiling on `wasm32` with `--no-default-features`, plus `pyo3 0.27` FFI bridge with `PyConfig` `uv`-venv auto-discovery and thread-safe tracing lock in both Python & Rust); verified 4/4 Rust schema tests + 7/7 multi-architecture PyO3 integration tests + `clippy -D warnings` + 26/26 Python tests

## v0.4: Repository Classification & Zero-Weight Auxiliary Enrichment

- [x] **T15** *(DONE)*: Extend `GraphIR` schema (`schema.py`) with optional repository enrichment & `safetensors` weight-level audit models (`RepoKind`, `SafetensorsAudit`, `SafetensorsDtypeStat`, `PreprocessorInfo`, `GenerationInfo`, `TokenizerInfo`, `RepoEnrichment`, `WeightSpec.checkpoint_*`, `GraphSummary.actual_checkpoint_bytes`)
- [x] **T16** *(DONE)*: Implement zero-weight repository classifier & `safetensors` Header auditor (`repo_probe.py`) — classifies `transformers` / `peft_adapter` / `diffusers` / `gguf` / `unknown`, parses local & HF single/sharded safetensors headers (single-request `get_sharded_safetensors_metadata` + selective fallback), computes exact `data_offsets` byte totals, maps folded representative layers back to original checkpoint indices, and detects packed/fused/tied/missing/MTP extra keys
- [x] **T17** *(DONE)*: Add modality-matched P1 auxiliary metadata loaders (`preprocessor_config.json`, `video_preprocessor_config.json`, `generation_config.json`, `tokenizer_config.json`) in `repo_probe.py` with unit tests covering local fixtures and graceful fallback warnings
- [x] **T18** *(DONE)*: Wire `enrich` into `tracer.py`, `__init__.py`, `exporter.py` (Model Explorer root & weight attributes), and `cli.py` (`--no-enrich`, `probe` summary lines) with tests
- [x] **T19** *(DONE)*: Synchronize `rust/` (`llm-dag-tracer-rs` `schema.rs`, `lib.rs`, `ffi.rs`, `pyo3_integration.rs`) with the enriched `GraphIR` JSON Schema and run live HF verification across dense/MoE/MLA-FP8/VLM repos (Scheme A gate) — 4/4 Rust schema + 8/8 PyO3 tests + `clippy -D warnings` + `wasm32` passed; 8/8 live HF repos (`Qwen2.5-7B`, `Qwen3-30B-A3B`, `DeepSeek-V3` 163/163 shards 641.29 GiB + MTP layer 61, `Qwen2.5-VL-7B` text/vision, `Qwen3.5-2B` text/vision, `SigLIP-SO400M`) passed with 0 missing weights and 0 warnings
- [x] **T20** *(DONE)*: Add P2 PEFT/LoRA `adapter_config.json` support (`AdapterInfo`), base-model chaining (`--base-model` override), node-level LoRA target matching & trainable param accounting, Rust schema sync, and tests (Scheme B) — supports LoRA/DoRA/rsLoRA, `rank_pattern`/`alpha_pattern`, `all-linear`, `exclude_modules`, `adapter_model.safetensors` header stats, Model Explorer border highlight; verified 34/34 Python tests + 4/4 Rust schema + 9/9 PyO3 tests + `clippy -D warnings` + `wasm32`

## v0.5: Audio Understanding & Generation (`transformers`, Zero New Dependencies)

- [x] **T21** *(DONE)*: Implement `AudioWrapper` and audio sub-config resolution (`audio_config` / `audio_encoder` / standalone audio configs) in `meta_loader.py` — construct Mel spectrogram (`[B, feature_size, T]`, Whisper / Qwen2-Audio / Qwen2.5-Omni `audio_tower`) and raw waveform (`[B, samples]`, Wav2Vec2 / HuBERT / EnCodec / Mimi) meta inputs from `config.json` + optional `preprocessor_config.json` (`feature_size`, `sampling_rate`, `nb_max_frames`), reusing `nn.Conv1d` leaf collapse & FLOPs — added `AudioWrapper`, `PackedAudioWrapper`, nested `thinker_config` audio resolution, `_freeze_static_conv_padding`, SDPA->eager fallback, `ConvTranspose1d`/`ParametrizedConv1d` collapse & FLOPs, and legacy `weight_g`/`weight_v` safetensors matching (`40/40` tests, ruff clean)
- [x] **T22** *(DONE)*: Support encoder-decoder and audio codec/generation models (`Whisper` encoder+decoder, `EnCodec` / `Mimi` encode/decode, `MusicGen` sub-components) with representative folding for `encoder_layers` / `decoder_layers` and multi-graph export — added unified `find_folded_layer_segment` / `match_folded_layer_namespace` (excluding SEANet/RVQ non-folded layers), `T5` layer-0 relative-bias archetype folding, `Seq2SeqDecoderWrapper` / `AudioCodecDecoderWrapper` / `TextEncoderWrapper` / `MusicgenDecoderWrapper`, `trace_components` / `extract_components`, unique multi-graph IDs, and CLI `--component all` (`9/9` audio tests with exact param/FLOPs folding parity, ruff clean)
- [x] **T23** *(DONE)*: Pass offline audio unit tests + live Hugging Face audio smoke suite (`openai/whisper-large-v3`, `facebook/wav2vec2-base`, `facebook/encodec_24khz`, `Qwen/Qwen2-Audio-7B-Instruct --component audio`, `facebook/musicgen-small`) including zero-weight `safetensors` header audit (`missing=0`) — pruned unused lifted placeholders while preserving tied `state_dict` aliases, mapped transformers v5 Mimi submodule renames, synced Rust `ComponentKind` + PyO3 Whisper test; verified `43/43` Python + `4/4` Rust schema + `10/10` PyO3 + `clippy` + `wasm32` + `6/6` live HF audio repos (`whisper-large-v3` enc/dec, `wav2vec2-base`, `encodec_24khz` enc/dec, `Qwen2-Audio-7B-Instruct` audio, `musicgen-small` 4-comp, `kyutai/mimi` enc/dec — all `export_non_strict`, `dyn=0`, `warns=0`, `missing=0`)

## v0.6: Image, Video & Audio Diffusion Pipelines (`[diffusers]` Optional Extra)

- [x] **T24** *(DONE)*: Add `diffusers` optional dependency extra (`pyproject.toml`) with clear install hint when tracing `model_index.json` repos without it; extend `schema.py` & `rust/src/schema.rs` only as needed for multi-component pipeline metadata (keeping `schema_version = 1` strictly backwards-compatible) — added `diffusers>=0.32` extra (`diffusers 0.43.0` resolved), `RepoEnrichment.pipeline_class` synced in Python & Rust, `format_missing_diffusers_error` install hint, and multi-stack MMDiT layer tokens (`transformer_blocks`/`single_transformer_blocks`) with `lookup_folded_repeat`/`lookup_folded_origin`
- [x] **T25** *(DONE)*: Implement `diffusers_loader.py` parsing `model_index.json` and instantiating sub-components on `meta` via `init_params_on_meta()` (`ModelMixin.from_config` for `transformer`/`unet`/`vae`/`controlnet`, reusing `transformers` loader for `text_encoder*`), plus DiT/MMDiT representative layer folding (`num_layers`, `num_single_layers` with exact full-model param & FLOPs restoration) — implemented with exact dual-stream MMDiT (`FLUX`), SD3 (`dual_attention_layers` + final `context_pre_only`), and single-stack DiT folding
- [x] **T26** *(DONE)*: Add Image Diffusion tracers (`UNet2DConditionModel` SD1.5/SDXL, `SD3Transformer2DModel` SD3.5, `FluxTransformer2DModel` FLUX.1, `Sana`/`PixArt`/`QwenImage` DiT, `AutoencoderKL` encode/decode) with configurable `--height` / `--width` latent dimensions — verified SD1.5/SDXL UNet, SD3.5, FLUX.1/FLUX.2, Sana, PixArt, QwenImage, AutoencoderKL enc/dec, and ControlNet with exact param/FLOPs folding parity (`test_diffusers.py` 5/5 passed, ruff clean)
- [x] **T27** *(DONE)*: Add Video & Audio Diffusion tracers — 5D spacetime latent inputs `[B, C, T, H, W]` (`--num-frames`), 3D VAE, and 3D RoPE (`WanTransformer3DModel`, `CogVideoXTransformer3DModel`, `HunyuanVideoTransformer3DModel`, `LTXVideoTransformer3DModel`), plus `StableAudioDiTModel` / `AudioLDM` — verified exact param/FLOPs folding parity across Wan 2.1, AutoencoderKLWan, CogVideoX 3D RoPE, HunyuanVideo dual+single stream, LTXVideo, StableAudioDiT, StableAudioProjectionModel, AutoencoderOobleck enc/dec, and AudioLDM UNet (`test_diffusers.py` 7/7 passed, ruff clean)
- [x] **T28** *(DONE)*: Add `--component all` multi-graph pipeline export (single `model_explorer.json` collection containing `text_encoder*` + `transformer`/`unet` + `vae` + per-graph `NodeData` FLOPs/activation heatmaps) and sub-directory `safetensors` header auditing (`transformer/diffusion_pytorch_model.safetensors[.index.json]`, `vae/...`) — wired `diffusers_loader` into `tracer.py`, `__init__.py`, `cli.py` (`--height`/`--width`/`--num-frames`, open `--component` + `pipe  :` summary), and added 1-level local subdir probing + sharded/single subdir `safetensors` auditing + per-token MMDiT extra-layer bounds (`21/21` passed, ruff clean)
- [x] **T29** *(DONE)*: Verify offline unit tests + live HF `diffusers` zero-weight smoke suite (SDXL, SD3.5, FLUX.1-schnell, Wan 2.1, Stable Audio Open), synchronize Rust `llm-dag-tracer-rs` schema & PyO3 tests, and pass full quality gates (`ruff`, `pytest`, `clippy`, `wasm32`) — fixed `text_model.` prefix, legacy `Transformer2DModel -> PixArtTransformer2DModel` alias, `model_index.json` precedence over stub `config.json` (HunyuanVideo), and AudioLDM `simple_projection` + heterogeneous `cross_attention_dim`; synced Rust `ComponentKind`, `TraceOptions.{height,width,num_frames}`, `extract_components_model_explorer_json`, and Flux PyO3 test; verified `51/51` Python + `4/4` Rust schema + `11/11` PyO3 + `clippy` + `wasm32` + `8` live ungated HF diffusion pipelines (`SDXL` 5/5 `missing=0`, `Wan2.1-T2V-1.3B` 4/4 `missing=0` 26.9 GiB, `LTX-Video` 4/4 `missing=0` 26.5 GiB, `PixArt-Sigma` 4/4 `missing=0`, `CogVideoX-5b` 3/3 `missing=0`, `Qwen/Qwen-Image` 20.43B / 38.05 GiB `missing=0`, `HunyuanVideo` 12.82B / 23.88 GiB `missing=0`, `AudioLDM` UNet `missing=0`; FLUX.1-schnell / SD3.5 / Stable Audio Open are 401 gated without `HF_TOKEN` and verified via exact offline parity tests)

## v0.7: Embodied AI / VLA & Robot Policy Models (`transformers` + `[lerobot]` Optional Extra)

- [x] **T30** *(DONE)*: Audit & verify `transformers`-based VLA architectures (PaliGemma-VLA, OpenVLA / Prismatic vision+projector+LLM, SpatialVLA); add `RepoKind` `"lerobot"` classification in `repo_probe.py` (detecting `lerobot` policy `config.json` `type`: `act`/`diffusion`/`vqbet`/`smolvla`/`pi0`/`pi05`/`groot`) and actionable diagnostics for unsupported JAX-only repos (native OpenPI JAX / Octo) — added `RepoKind::Lerobot` + `ComponentKind::ActionExpert` (Python & Rust), nested `vlm_config` + `dit_config` support for `PI0`/`PI05`, safe inline sub-config fallback for custom `auto_map` VLAs, and JAX/Flax/Orbax detection; verified live `openvla/openvla-7b` (`6.74B`, `14.05 GiB`, `missing=0`), `IPEC-COMMUNITY/spatialvla-4b-224-pt` (`gemma2` + `siglip`, `7.50 GiB`, `missing=0`), `rail-berkeley/octo-small-1.5` (JAX error), and 6/6 live LeRobot policy classifications (`act`/`diffusion`/`vqbet`/`smolvla`/`pi0`/`pi05`)
- [x] **T31** *(DONE)*: Add `lerobot` optional extra (`pyproject.toml`) and implement `lerobot_loader.py` for zero-weight `meta` instantiation & tracing of PyTorch robot policies (**ACT**, **Diffusion Policy**, **VQ-BeT**, **SmolVLA**, **Pi0 / Pi0.5**), deriving camera image (`[B, C, H, W]`), state (`[B, state_dim]`), and action-chunk (`[B, chunk_size, action_dim]`) meta tensors from `input_features` / `output_features` — added `lerobot>=0.4` & `all` extras (`lerobot 0.7.0`), zero-weight config sanitization (`pretrained_backbone_weights=None`, `load_vlm_weights=False`, `compile_model=False`, `_StubTokenizer`), exact unfolded param stats before layer slicing, direct `policy.model` bypass of `@torch.no_grad()` on ACT, and `tracer.py` wiring (`test_lerobot_vla.py` 4/4 passed offline, ruff clean)
- [x] **T32** *(DONE)*: Synchronize Rust `llm-dag-tracer-rs` (`RepoKind::Lerobot` + optional fields/options) & PyO3 tests, verify live HF `lerobot` / VLA checkpoints (`safetensors` header parity), and run a live public HF PEFT/LoRA repo smoke test — added `transformers v5` `.vision_tower. -> .vision_tower.vision_model.` mapping + reverse sibling `lm_head.weight` tie check (`6/6` live LeRobot repos `missing=0`: `act_aloha_sim_insertion_human`, `diffusion_pusht`, `vqbet_pusht`, `smolvla_base`, `pi0_base` 4.03B / 13.04 GiB, `pi05_base` 4.14B / 13.47 GiB), live PEFT/LoRA smoke (`posprivacy/teachmaster` -> `Qwen/Qwen3.8-27B`, `r=64/alpha=128`, 64 mods `+41.94M` = exact `160.00 MiB` fp32), and Rust `lerobot_act_policy_over_pyo3` (`55/55` Python + `4/4` Rust schema + `12/12` PyO3 + `clippy` + `wasm32`)
- [x] **T33** *(DONE)*: Pass cross-modality release gate (`LLM` + `VLM` + `LoRA` + `Audio` + `Image/Video/Audio Diffusion` + `Embodied VLA/Policy`), update `README.md` with per-modality command matrix, bump version, merge into `main`, and tag — bumped `0.4.0 -> 0.7.0`, updated `README.md` per-modality matrix & extras (`[diffusers]`, `[lerobot]`, `[all]`), passed style audit (`0` tabs, `0` non-test `unwrap`/`expect`), `ruff` (`0` errors), `pytest` (`55/55`), Rust `fmt` + `clippy -D warnings` (both features) + `wasm32` + `4/4` unit + `12/12` PyO3, and `9/9` live HF cross-modality regression matrix (`740+ GiB`, all `export_non_strict`, `dyn=0`, `miss=0` in `30.7s`); merged into `main` and tagged local `v0.7.0` (awaiting push confirmation)

## v0.8: Rust CLI Binary (PyO3 Embedded CPython, Scheme A)

- [x] **T34** *(DONE)*: Extract `discover_components` from `trace_components` in `tracer.py` and add single-pass `extract_bundle` API in `__init__.py` (producing `irs_json`, optional `model_explorer_json`, and optional `node_data_{flops,activation_bytes}_json` in a single trace) with Python unit tests — added `discover_components`, `discover_components_json`, and `extract_bundle` (`config_json` + multi-mode + single-pass verified; `test_exporter_cli.py` 9/9 passed, ruff clean)
- [x] **T35** *(DONE)*: Add `rust/build.rs` (embedding Unix `libpython` `rpath` and compile-time `LLM_DAG_TRACER_BUILD_VENV`), fix `--venv` pre-init ordering via `set_preferred_venv`, and expose `discover_components` & `extract_bundle` (with optional Python `sys.stdout -> stderr` redirection) in `rust/src/ffi.rs` & `lib.rs` while keeping `wasm32` / `--no-default-features` intact — added zero-dep `rust/build.rs`, `ComponentDiscovery`, `BundleOptions`, `ExtractedBundle`, `set_preferred_venv`, `discover_components`, `extract_bundle`, `extract_bundle_from_config_json`, and stdout redirection (`wasm32` + dual `clippy -D warnings` + `discover_components_and_extract_bundle_over_pyo3` passed)
- [x] **T36** *(DONE)*: Add opt-in `cli = ["pyo3", "dep:clap"]` feature and `rust/src/bin/llm-dag-tracer.rs` implementing `extract` (full parity with `cli.py` + `--stdout`, `--from-config`, `--model-id`, `--json-summary`, `--quiet`), `components`, `schema`, and pure-Rust zero-Python `validate` & `inspect` subcommands — added `clap 4.6` under opt-in `cli` feature and `[[bin]] llm-dag-tracer` with zero `unwrap`/`expect`, broken-pipe handling, and `clippy --features cli --all-targets -- -D warnings` clean
- [x] **T37** *(DONE)*: Add end-to-end Rust CLI binary integration tests (running compiled binary from outside the repo with `VIRTUAL_ENV` and `DYLD_LIBRARY_PATH` unset), pass full release gates (`ruff`, `pytest`, `cargo fmt`, `clippy -D warnings` across all feature sets, `wasm32`), update `README.md`, and install to `~/.cargo/bin/llm-dag-tracer` — added `rust/tests/cli_integration.rs` (3/3 passed from `/tmp` with all Python/loader env vars stripped), updated `README.md` CLI section, verified style audit (24 files, 0 tabs, 0 non-test `unwrap`/`expect`), `ruff` clean, `pytest` `57/57`, `wasm32` + 3-feature `clippy -D warnings`, Rust `4/4` unit + `13/13` PyO3 + `3/3` CLI, and installed `1.8M` release binary to `~/.cargo/bin/llm-dag-tracer` (live pipe smoke passed from `/tmp`)
- [x] **T38** *(DONE)*: Expand offline multi-modality Rust CLI matrix & independent FLOPs/parameter calibration — cover all 6 local fixture families in `rust/tests/cli_integration.rs` (LLM Dense/MoE/FP8, VLM NaViT, PEFT/LoRA `--base-model`, Whisper `--component all`, FLUX `--component all --height --width` + subdir `safetensors`, LeRobot ACT, plus GGUF/JAX exit code `1`); add `tests/test_calibration_offline.py` cross-checking `full_flops` against `torch.utils.flop_counter.FlopCounterMode` / analytic formulas, verifying unfolded `full_param_count` (incl. tied weights & LoRA), and checking Rust CLI vs Python CLI output parity — added `cli_extract_multimodality_offline_matrix` & `cli_rejects_unsupported_gguf_and_jax_repos` (`5/5` CLI integration tests) and `tests/test_calibration_offline.py` (`4/4` exact 0-diff `FlopCounterMode` + `grouped_mm`/`batched_mm` MoE delta + unfolded tied/LoRA/DoRA param parity + exact Rust vs Python CLI JSON parity; `ruff` & `clippy -D warnings` clean)
- [x] **T39** *(DONE)*: Build versioned live Hugging Face zero-weight golden calibration suite — add `calibration/hf_matrix.json` (~20–25 ungated repos across LLM/VLM/LoRA/Audio/Diffusion/VLA/LeRobot + optional `HF_TOKEN` gated group + negative GGUF/JAX cases) and `scripts/calibrate.py` invoking the compiled `llm-dag-tracer` Rust CLI binary (`--json-summary` + `validate --strict-static`, supporting `--suite smoke|full|gated`, `--modality`, `--update-baseline`), then run the full suite once to capture verified baselines — captured verified baselines across `31` positive ungated HF repos (`57` graphs: LLM/VLM/LoRA/Audio/Image-Video-Audio Diffusion/VLA/LeRobot 6 policies, all `export_non_strict`, `dyn=0`, `missing=0`) + `2` live negative cases (`neg_gguf_qwen`, `neg_jax_octo`, `33/33` PASS) + `3` gated stubs (`HF_TOKEN`); fixed `AutoencoderKLCogVideoX` pixel-space `sample_height`/`sample_width` handling in `diffusers_loader.py` (`4/4` components passing, `test_diffusers.py` `8/8`) and reverse-validated +1 FLOPs baseline drift exits `1`
- [x] **T40** *(DONE)*: Add lightweight downstream integration examples (`examples/configs/` small representative JSON fixtures and `examples/cli_usage.sh` demonstrating `components`, `extract --stdout`, `--json-summary`, `validate`, `inspect`, and error exit codes; no multi-MB generated JSON committed) — added 6 tiny offline configs under `examples/configs/` (`qwen2`, `deepseek_v3_fp8`, `whisper`, `qwen2_5_vl_vision`, `flux_mini`, `lerobot_act_mini`) and executable `examples/cli_usage.sh` (`36K` total; all 7 flows incl. exit codes `1`/`2` passed in `23s` against `~/.cargo/bin/llm-dag-tracer`)
- [x] **T41** *(DONE)*: Add direct built-in `transformers` architecture tracing & discovery (no HF repo or manual `config.json` required) — expose `list_builtin_architectures` / `--arch <model_type|ClassName>` (e.g. `LlamaForCausalLM`, `llama`, supporting `--granularity aten|module` and `--mode prefill|decode|both`) across Python API, `rust/src/ffi.rs`, and Rust CLI (`llm-dag-tracer archs [--family causal-lm|seq2seq|masked-lm|vlm|speech|vision|all] [--json]` and `llm-dag-tracer extract --arch <NAME>`), plus an offline mock `auto_map` `modeling_*.py` regression test covering `--trust-remote-code` zero-weight loading — added `list_builtin_architectures` & `resolve_builtin_arch_config` (with tuple flattening & canonical class-name prefix tie-breaking so `LlamaForCausalLM -> llama` rather than `exaone`), `extract_bundle(..., arch=...)`, Python & Rust `archs [--family] [--filter] [--json]` + `extract --arch`, `BuiltinArchitecture` (`wasm32`-clean), and offline mock `auto_map` `modeling_*.py` tests (verified reject without / trace with `--trust-remote-code`); `test_exporter_cli.py` `11/11`, PyO3, CLI integration, `wasm32`, and `clippy -D warnings` clean
- [x] **T42** *(DONE)*: Fix shared `transformers` folding edge cases and sweep all built-in `CausalLM` (Decoder) architectures — guard read-only `@property` `layer_types` / `layers_block_type` during `plan_layer_folding` (unlocking `mamba`, `mamba2`, `jamba`, `recurrent_gemma`) and check `rwkv` / `zamba2` generic folding boundaries; add a sweep script reporting compatibility status (`PASS` / `NEED_CONFIG_FIELD` / `UNSUPPORTED_OP`) and ATen base-operator distribution (`op_counts`) across all 204 `CausalLM` architectures (re-evaluate unbuilt custom hacks only if a failure class hits `>= 3` models or a requested architecture) — added `_safe_cfg_getattr`/`_safe_cfg_int` (handling `transformers v5` `AmbiguousGlobalPerLayerAttributeError` & list-valued `intermediate_size`), `_try_set_layer_sequence` (read-only `@property` guard + post-check fallback), `is_heterogeneous` safe unfold, and `hybrid_layer_ids` guard in `meta_loader.py`; added `scripts/sweep_transformers.py` + `calibration/causal_lm_sweep.md` (`168/204 -> 185/204` `PASS`, `+17` archs, all `export_non_strict`, `0` `draft_export`, `166` unique ATen ops, `8` `NEED_CONFIG_FIELD`, `11` `UNSUPPORTED_OP` with 0 clusters `>= 3`; `rwkv` & `zamba` pass unfolded with `--no-fold-layers` `param_diff=0`); added `test_meta_loader.py` regressions, updated `README.md`, passed full Python (`64/64`) + Rust (`4` unit + `14` PyO3 + `6` CLI + `wasm32` + 3-feature `clippy -D warnings` + style audit `28` files) gates, and reinstalled `~/.cargo/bin/llm-dag-tracer`

## v0.9: Multi-Family Built-In `transformers` Architecture Coverage & Sweep Snapshots

- [x] **T43** *(DONE)*: Fix shared cross-family built-in architecture instantiation & routing clusters in `meta_loader.py` (`_instantiate_from_config_package` for `transformers.models.*` sub-configs missing from `AutoModel`, standalone CNN & `*ForImageClassification` auto-routing + `VisionWrapper` `logits`/`feature_maps` handling, `*ForMaskedLM` dispatch & `use_cache` signature guard, audio `encoder_config` routing, and `head_dim=None` backfill when divisible and non-MLA) with offline regression tests — added `resolve_builtin_arch_config(..., family=...)`, `_instantiate_from_config_package` (strictly scoped to `transformers.models.*`), `num_channels`/`*ForImageClassification` auto-routing & `VisionWrapper` `logits`/`feature_maps[-1]` extraction, `*ForMaskedLM` dispatch + `PrefillWrapper` signature guards, audio `encoder_config` routing (skipping `_is_waveform_codec_config` like `Mimi`), time-first `[B, T, F]` mel detection (`subsampling_conv_channels`/`input_feat_per_channel`/`feature_projection_input_dim`), `speech_encoder`/`get_encoder()` extraction, `head_dim=None` backfill, singular `layer` foldable token & `subsampling` parent exclusion in `schema.py`, and `_is_non_uniform_layer_stack` guard for hierarchical CNNs & unsplit dual encoder-decoder stacks (cutting folded param mismatches across `vision`/`speech`/`masked-lm` from `46` to `7`, `vision` `0` mismatches); verified `test_meta_loader.py` `8/8`, `test_audio.py` `9/9` (full `pytest` `65/65`), `ruff` clean, and Rust `4` unit + `6` CLI + `14` PyO3 passed
- [x] **T44** *(DONE)*: Upgrade `scripts/sweep_transformers.py` to default to `--component auto`, resolve canonical family class names, and support `--all-families` unified summary; re-sweep all 6 built-in `transformers` families (`causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm`, `vision`) and commit refreshed `calibration/causal_lm_sweep.md` + `calibration/transformers_sweep.md` — switched default `--component` to `auto`, resolved configs with `family=entry_family`, added `--all-families` + `--causal-lm-md` unified Markdown reporting; achieved **354/403 (87.8%)** deduplicated `PASS` (`0` `draft_export`, `194` unique ATen ops): `causal-lm` `185->190/204 (93.1%)`, `vlm` `77->88/106 (83.0%)`, `seq2seq` `28/38 (73.7%)`, `speech` `13->16/22 (72.7%)`, `masked-lm` `46->48/51 (94.1%)`, `vision` `3->38/42 (90.5%)`
- [x] **T45** *(DONE)*: Update `README.md` with the 6-family built-in coverage table and gated `HF_TOKEN` calibration note, run full Python + Rust quality gates and live smoke check, and finalize `feat/multifamily-arch-sweep` — documented 6-family coverage (`354/403 = 87.8%`), `--all-families` command, and `HF_TOKEN` gated baseline capture note in `README.md`; verified `ruff` clean, `pytest` `65/65`, style audit `28` files `0` tabs, Rust `4` unit + `6` CLI + `14` PyO3 passed, `speech` sweep re-check `16/22`, and live HF calibration `smoke` `13/13 PASS` (`104.3s`) + `kyutai_mimi` `1/1 PASS` (`10.3s`) with zero drift; gated 3 cases skipped as `HF_TOKEN` / `~/.cache/huggingface/token` is unset

## Post-v0.9: Full Inventory, v5 MoE Folding Parity & Encoder-Decoder Routing

- [x] **T46** *(DONE)*: Sync sanitized full operator & architecture inventory (`calibration/supported_ops_and_architectures.md`) with repo-relative links and link from `README.md`; clean up 5 merged local feature branches (`git branch -d`) and confirm `HF_TOKEN` gated calibration status (unset -> 3 gated cases stay skipped)
- [x] **T47** *(DONE)*: Fix `transformers v5` `mlp_layer_types` / `indexer_types` / `no_rope_layers` / `num_dense_layers` / `moe_num_experts` / `moe_layer_start_index` folding parity, `__dict__` layer-count preference (`longcat_flash`), `num_blocks` sync (`xlstm`), `kv_source_layers` KV-sharing check, `unfolded_prefixes` auxiliary stack guard, `seamless_m4t*` `speech_encoder_layers` + `adapter` exclusion, `UMT5EncoderModel` dispatch, `modernbert*` layer-0 archetype, `mllama` `cross_attention_layers`, `reformer` `attn_layers`, `xlm`/`flaubert` parallel tokens, plus `AutoModel` `.get_encoder()` & composite `(encoder, decoder)` routing (`schema.py`, `meta_loader.py`, `test_meta_loader.py`) — cut folded param mismatches across all 6 families from **`49` to `7`** (`335` checked, `0` diffs in `vision`/`speech`/`masked-lm`/`seq2seq`) and unlocked `+8` unique `model_type`s (`m2m_100`, `pegasus_x`, `t5gemma`, `t5gemma2`, `fsmt`, `encoder-decoder`, `vision-encoder-decoder`, `speech-encoder-decoder`)
- [x] **T48** *(DONE)*: Re-sweep all 6 built-in `transformers` families (`354 -> 362/403 = 89.8%` deduplicated `PASS`, `0` `draft_export`, `192` unique ATen ops in `209.2s`), refresh `calibration/transformers_sweep.md`, `calibration/causal_lm_sweep.md`, `calibration/supported_ops_and_architectures.md`, and `README.md`; verified `ruff` clean, `pytest` `66/66`, style/leak audit clean (`0` tabs), Rust `4` unit + `6` CLI + `14` PyO3, and live HF `smoke` `13/13 PASS` (`107.6s`)

## v0.10: Accuracy Hardening, Multi-Mode Verification & Portability

### Phase A: Empirical Audits & Baseline Re-Verification

- [x] **T49** *(DONE)*: Re-run full live HF golden calibration on `v0.9.1` — `scripts/calibrate.py --suite full` passed **`33/33 PASS, 0 FAIL, 0 SKIP`** in `276.5s` (`31` ungated repos / `57` graphs + `2` negative cases, zero drift against `calibration/hf_matrix.json`; `3` gated cases remain skipped without `HF_TOKEN`)
- [x] **T50** *(DONE)*: Audit folded FLOPs parity, `module` vs `aten` parity & higher-order subgraphs — `module` vs `aten` **`362/362` exact `0`-diff**; `11/18` `wrap_with_set_grad_enabled` archs contain real compute ops inside (`hrm_text` `2817` inner nodes, `dots3_note*` `1313`, `mistral_large4` `333`, `hy_v4*` `210`, `glm_moe_dsa` `202`, `deepseek_v32`/`axk2` `190`, `glm5_next` `108`, `reformer` `88` w/ `full_flops=0`); `flat_apply` (`t5gemma2`, `unlimited_ocr`) has `0` `get_attr` subgraphs; `298` unique folded archs scanned (`0` `unfolded_prefixes` hazard nodes in `_node_layer_scale`), `109` directly unfolded-compared (`0` timeouts/errors) with only **`3` FLOPs diffs**: `albert` (`-91.48%`, shared-weight loop, `param_diff=0`) and `inkling2_loop` / `inkling2_loop_text` (`-45.90%`, `param_diff=-28.36M`)
- [x] **T51** *(DONE)*: Sample-check real HF `config.json` repos for default-config sweep failures — probed `21` public repos in `82.2s`: **`9/19` accessible repos PASS directly (`dyn=False`)** (`deepseek_v2`, `lfm2_moe`, `nemotron`, `esm`, `glm4v`, `glm4v_moe`, `dots1`, `qwen3_omni_moe_thinker`, `siglip2` text), confirming upstream zero-arg `Config()` omissions; `2` gated (`dbrx`, `chameleon`); `10` genuine failures (`rwkv`/`zamba` fold-only, `longformer` `attention_window` len on fold, `xmod`, `kosmos-2`, `idefics`, `led`, `switch_transformers`, `nllb-moe`, `speecht5`)

### Phase B: Core Correctness & Operator FLOPs Accuracy

- [x] **T52** *(DONE)*: Inline `wrap_with_set_grad_enabled` subgraphs in `tracer.py` — added recursive `_inline_grad_mode_subgraphs` (`c33d65d`); eliminated all `wrap_with_set_grad_enabled` nodes across `18/18` affected archs (`0` remaining, `18/18` `module==aten` exact parity & DAG invariants clean: `reformer` `0->0.10G` / `23->105` ops, `deepseek_v32` `+13.69G`, `mistral_large4` `+30.16G`, `hrm_text` `+23.57G`, `glm_moe_dsa` `+11.74G`); `test_tracer.py` `13/13` & `ruff` clean (`flat_apply` left untouched per `T50`: `0` `get_attr` subgraphs)
- [x] **T53** *(DONE)*: Add analytic `2 * MACs` FLOPs for `aten.einsum.default` & `aten.baddbmm.default` — added `_expand_einsum_subscripts` + `_estimate_einsum_flops` and `aten.baddbmm.*` in `tracer.py`, plus `einsum`/`baddbmm` palette colors in `exporter.py` (`81588ec`); exact `0`-diff parity verified against `FlopCounterMode` across `8` real `einsum` patterns (incl. uppercase, `...`, broadcast, implicit rhs), non-contraction/dynamic/malformed safety (`0`), plus folded end-to-end `BloomForCausalLM` and `Mamba2ForCausalLM` (`aten` & `module`); `ruff` clean
- [x] **T54** *(DONE)*: Fix folded FLOPs scaling drift & remaining `7` folded param diffs — added `num_hidden_groups < num_layers` (`albert`), `loop_num_passes > 1` (`inkling2_loop*`), and `aligner_num_add_layers > 0` (`evolla`) guards in `_is_non_uniform_layer_stack` (`7963540`, `schema_version=1` unchanged); eliminated all `3` FLOPs diffs (`albert` `3.30G->38.75G`, `inkling2_loop{,_text}` `42.47G->78.51G`) and `evolla` (`+4.83B`) / `inkling2_loop*` (`-28.36M`) param diffs (`4` remaining diffs are `<=0.003%` single-layer norm/bias offsets w/ `0` FLOPs diff: `gpt_neox_japanese`, `zaya`, `inkling2`, `inkling2_text`); re-verified `0`-diff folded FLOPs on `mamba2` (`1/64`), `bloom`, `xlnet` post-`T53`; no `_node_layer_scale` plumbing needed per `T50` (`0` hazard nodes)

### Phase C: Vision Tower & Multi-Mode / Multi-Component Sweeps

- [x] **T55** *(DONE)*: Support `siglip2` vision encoder in `meta_loader.py` — added `PatchifiedVisionWrapper` + static `pixel_attention_mask`/`spatial_shapes` meta inputs (`703cfde`); verified `Siglip2ForImageClassification`, `Siglip2VisionConfig`, `Siglip2Config --component vision` (`L=1/12`, `ops=148`, `92.93M`, `46.92G`, `dyn=False`, `pdiff=0`, `fdiff=0`) + live HF `google/siglip2-base-patch16-224` & `google/siglip2-base-patch16-naflex` (`export_non_strict`, `missing=0`); unit test & `ruff` clean
- [x] **T56** *(DONE)*: Sweep non-default execution modes & components across built-in families — added `_PerLayerConfigView` per-layer KV cache dims (`causal-lm:decode` `170 -> 176/204 = 86.3%`, `+6`, unlocking `gemma4*` & `dots3_note*`), extended `_ROLE_CLASS_SUFFIXES['vision']` + `modeling_*` fallback + `NaViTVisionWrapper` `pixel_values` detection (`vlm:vision` `48 -> 58/106 = 54.7%`, `+10`; `58/97 = 59.8%` w/ `vision_config`), plus `seq2seq:all` `27/38 (71.1%)`, `speech:all` `11/22 (50.0%)`, `seq2seq:decoder` `2/38` (`no_comp=36`), `speech:decoder` `4/22` (`no_comp=17`), all `0` `draft_export` / `0` crashes (`176.5s`); saved `calibration/multimode_sweep.md` & regression test (`525317f`)
- [x] **T57** *(DONE)*: Investigate the `3` passing architectures with `has_dynamic_dims=True` — all 3 stem from inherently data-dependent upstream ops (no avoidable wrapper defect), documented in `calibration/multimode_sweep.md` (`525317f`): `blt` (`1623/3433`, entropy patcher boolean-mask `aten.index.Tensor` at `modeling_blt.py:919`), `jetmoe` (`45/227`, sparse MoE `aten.split_with_sizes.default` at `modeling_jetmoe.py:152`), `reformer` (`5/105`, axial pos `position_ids.max().item()` at `modeling_reformer.py:282`)

### Phase D: Engineering Hygiene, MIT License, CI & Release Gate

- [x] **T58** *(DONE)*: Fix inventory typo (`354 -> 362`) & integrate inventory generator into `scripts/` — fixed `calibration/supported_ops_and_architectures.md#L445` (`354 -> 362`) and added `render_inventory_markdown` + `--inventory-md` + `--from-json` to `scripts/sweep_transformers.py` (`d94120d`, dynamic pass counts, `einsum`/`baddbmm` FLOPs flags, `/(Users|home)/` `<local-path>` redaction, dynamic multi-backtick fencing, uniform table column check); smoke-tested (`668` lines, `0` leaks) & `ruff` clean
- [x] **T59** *(DONE)*: Remove hardcoded `/Users/hal/.target` paths & switch license uniformly to `MIT` — added root `MIT` `LICENSE` (`Copyright (c) 2026 yuxuetr`), set `license = "MIT"` in `pyproject.toml`, updated `rust/Cargo.toml` `Apache-2.0 -> MIT`, and replaced `/Users/hal/.target` in `tests/test_calibration_offline.py` & `scripts/calibrate.py` with `CARGO_TARGET_DIR` / `Path.home() / ".target"` / `rust/target` (`5bea226`); verified `0` `/Users/` hits, `0` `apache` refs, `Cargo license: MIT`, `uv lock --check`, & `ruff` clean
- [x] **T60** *(DONE)*: Add GitHub Actions offline CI & verify dependency lower bounds — added `.github/workflows/ci.yml` (`f2a8df3`, Linux Python tab-check/`ruff`/`pytest` + Rust `fmt`/`wasm32`/3-feature `clippy -D warnings`/`cargo test --features cli` Linux `rpath`/zero non-test `unwrap`/`expect`), validated YAML syntax; aligned `pyproject.toml` bounds (`requires-python>=3.12,<3.14`, `transformers>=5.0`, `lerobot>=0.5`, matching unconditional `LinearAttentionCacheLayerMixin` import & `uv` resolver) and trimmed `105` stale 3.10/3.11 ghost splits from `uv.lock` (`194 -> 89` packages, zero Python 3.12 runtime version changes)
- [x] **T61** *(DONE)*: Verify `--component auto` display correctness & switch CLI default — verified concrete `ir.model.component` & Model Explorer graph IDs across all 9 modality classes (`0` literal `"auto"`), caught & fixed `Whisper` `auto + mode=decode` routing (`audio` encoder -> `decoder` guard in `prepare_meta_model`), updated both `cli.py` and `rust/src/bin/llm-dag-tracer.rs` to default `--component auto`, and added 8-modality regression test (`f54af82`, `ruff` & Rust `cli_integration` `6/6` passed)
- [x] **T62** *(DONE)*: Refresh 6-family sweep snapshots, inventory & `hf_matrix.json`, and pass full release gates — re-swept all 6 built-in families (`362 ->` **`365/403 = 90.6%`**, `+3`: `kosmos-2`, `kosmos-2.5`, `siglip2`, `0` regressions, `0` `draft_export`, **`196`** unique ATen ops, `wrap_with_set_grad_enabled` eliminated, `233.4s`); regenerated `transformers_sweep.md`, `causal_lm_sweep.md`, `supported_ops_and_architectures.md` (`672` lines, `0` `Other`, `0` leaks) and updated `README.md`; verified `ruff` `0` errors, `pytest` **`72/72`**, style audit (`26` files, `0` tabs, `0` prod `unwrap`/`expect`), Rust `fmt`/`wasm32`/3-feature `clippy -D warnings`/**`24/24`** (`4` unit + `6` CLI + `14` PyO3), Live HF `smoke` **`13/13 PASS`** (`112.4s`, zero drift; `full` `33/33 PASS` in `T49`; `3` gated skipped without `HF_TOKEN`), reinstalled `~/.cargo/bin/llm-dag-tracer`, and passed `/tmp` isolated smoke + `examples/cli_usage.sh`; released as `v0.10.0` (`eb72553`)

## v0.11: Generic Seq2Seq Decoders, Folding Bounds, LeRobot 0.7 & CI Hygiene

- [x] **T63** *(DONE)*: Upgrade `.github/workflows/ci.yml` actions (`actions/checkout@v7`, `astral-sh/setup-uv@v10.4.2`) to native Node.js 24 runtimes to clear runner deprecation annotations — verified both `action.yml` manifests declare `using: node24`, `enable-cache: true` intact, YAML & no-tab check passed
- [x] **T64** *(DONE)*: Extend `--component decoder` and `--component encoder` in `meta_loader.py` to support generic `is_encoder_decoder` text/speech models and composite `(encoder, decoder)` configs with representative layer folding parity tests — `seq2seq:decoder` **`2 -> 22/38`** (`22/25 = 88.0%` of `is_encoder_decoder`, `0` param/FLOPs diffs), `speech:decoder` **`4 -> 9/22`** (`+cohere_asr`, `0` diffs), `seq2seq:encoder` `28/38` (`+t5gemma`, `pegasus_x` `stagger_local_blocks` parity fixed, `pop2piano` block-0 relative bias fixed); `list_traceable_components` emits `["encoder", "decoder"]` for generic seq2seq (excluding `*EncoderModel`); verified `test_generic_seq2seq_decoder_and_encoder_folding_parity` + `test_audio` + `test_exporter_cli` (`21/21`) & `ruff` clean
- [x] **T65** *(DONE)*: Fix real-HF folding edge cases (`longformer` `attention_window`, `rwkv` single-layer div-by-zero, `zamba` `tie_weights_keys`) and diagnose/fix shared hybrid `causal-lm:decode` cache errors (`bamba`, `granitemoehybrid`) without fragile single-model hacks — sliced list-valued `attention_window` + `:win=` archetype (`longformer` folding parity fixed; note `torch.export` still hits upstream `is_global_attn.any().item()` like `led`), isolated `rwkv` layer-0 `pre_ln` (`2/N`, exact 0-diff params & FLOPs, never shrinks to 1), skipped folding on shared-transformer `zamba` (`attn_layer_period` + `>1` `hybrid` blocks), and remapped `attn_layer_indices` before `layer_types` (`bamba` hybrid decode now folds `6->2` w/ exact 0-diff parity; default zero-arg `BambaConfig`/`GraniteMoeHybridConfig` omit attention layers and hit upstream `create_causal_mask` while real hybrid configs both pass); `test_longformer_rwkv_zamba_and_bamba_folding_edge_cases` (`6.22s`) & `ruff` clean
- [x] **T66** *(DONE)*: Probe & add zero-weight loaders for registered `lerobot 0.7.0` classified policies (`tdmpc`, `xvla`, `groot`, `wall_x`) where feasible without weight downloads, and sync `repo_probe.py` `LEROBOT_POLICY_TYPES` with `lerobot 0.7.0` — added `_TdmpcWrapper` (all 5 TOLD heads: `action`/`next_latent`/`reward`/`q_values`/`value`) and `_XvlaWrapper` (static Florence-2 DaViT + BART encoder + `SoftPromptedTransformer` w/ exact unfolded param folding) (`6 -> 8` supported policies), added actionable diagnostics for `groot` (`from_pretrained` + `trust_remote_code=True`) and `wall_x` (missing `lerobot[wallx]` deps `peft`/`qwen-vl-utils`), noted `sac`/`reward_classifier`/`sarm`/`rtc` are unregistered in `lerobot 0.7.0`, and synced `LEROBOT_POLICY_TYPES` with all 29 registered `lerobot 0.7.0` policy types (retaining 4 legacy names); `test_lerobot_vla.py` `5/5` & `ruff` clean
- [x] **T67** *(DONE)*: Re-sweep 6-family and multi-mode matrices, refresh `calibration/` snapshots & `README.md`, and pass full Python + Rust offline gates and live HF `smoke` calibration — 6-family prefill sweep **`365 -> 367/403 (91.1%, +2: rwkv, zamba)`**, `0` regressions, `0` `draft_export`, `196` unique ATen ops (`242.3s`); 8-matrix multi-mode sweep (`203.9s`, `0` `draft_export`, `0` crashes): `causal-lm:decode` **`178/204 (87.3%, +2)`**, `vlm:vision` `58/106 (54.7%)`, `seq2seq:decoder` **`22/38 (57.9%; 22/25 = 88.0% of is_encoder_decoder)`**, `seq2seq:encoder` `28/38 (73.7%)`, `seq2seq:all` `26/38 (51 graphs)`, `speech:decoder` **`9/22 (40.9%; 9/12 = 75.0% of is_encoder_decoder)`**, `speech:encoder` `12/22 (54.5%)`, `speech:all` `11/22 (21 graphs)`; updated `test_meta_loader.py` `moonshine` assertion (`folded is True` w/ FLOPs parity); verified `ruff` `0` errors, `pytest` **`76/76`**, style/leak audit (`tabs=0`, `unwrap=0`, `leaks=[]`, `other=False`, `672` lines), Rust `cargo test --features cli` **`24/24`** (`29s`), live HF `smoke` **`13/13 PASS`** (`107.9s`, zero drift), plus live HF `RWKV/rwkv-4-169m-pile` (`L=2/12`), `Zyphra/Zamba-7B-v1` (`L=76/76`), and `google-t5/t5-small` (`text_encoder` + `decoder`) PASS

## v0.12: VLM Vision Tower & Audio Encoder Wrapper Coverage

- [x] **T68** *(DONE)*: Close shared `vlm:vision` wrapper gaps in `meta_loader.py` (`_StaticCuSeqlens` tensor helpers, `NaViTVisionWrapper` inferred `temporal_patch_size` / nested `num_grid_per_side` / `image_grid_thw` / `merge_sizes`, `VisionWrapper` `target_sizes` / `flattened_patches` / linear `patch_embedding` / `hidden_states` / `pixel_position_ids`, nested `encoder.vision_config`) with folding parity unit tests — (`de42adb`) `vlm:vision` **`58 -> 81/106` (`+23`; `81/99 = 81.8%` w/ vision config, `0` regressions, `23/23` exact `0`-diff param & FLOPs folding parity)**; skipped dead `target_sizes` branch (`minicpm*` upstream builds `cu_seqlens` without `kwargs` pop); `test_vlm_vision_shared_wrappers_and_folding_parity` (`13` archs, `17.68s`) & `ruff` clean
- [x] **T69** *(DONE)*: Close shared `AudioWrapper` speech/seq2seq encoder input-signature gaps in `meta_loader.py` (`input_features_mask`, `hidden_states` kwarg fallback, 3D `[B, C, T]` waveform encoders/tokenizers, and `subsampling_factor` time-first spectrogram layout) with folding parity unit tests — (`05bcbcc`) unlocked **8 unique audio encoders** (`audioflamingo3`, `musicflamingo`, `fun_asr_nano`, `granite_speech`, `granite_speech_plus`, `omniasr`, `vibevoice`, `nemo_speechlm`; `0` regressions, `0` `draft_export`, `0` dynamic dims): `seq2seq:encoder` **`28 -> 34/38`**, `seq2seq:all` **`26 -> 32/38` (`63` graphs)**, `speech:encoder` **`12 -> 17/22`**, `speech:all` **`11 -> 16/22` (`31` graphs)**; added `fun_asr_nano` `layer0`/`final_norm` (`70 -> 3`, clearing traced `num_timestamp_prediction_layers`) and `granite_speech*` `layer0` (`10 -> 2`, preserving mid-stack CTC head) folding archetypes for exact `0`-diff param & FLOPs parity; `test_audio.py` **`10/10`** (`23.00s`) & `ruff` clean
- [x] **T70** *(DONE)*: Re-sweep 6-family and 8-matrix multi-mode snapshots, refresh `calibration/` & `README.md`, and pass full Python + Rust offline gates and live HF `smoke` calibration (+ spot-checks on newly unlocked vision/audio models) — 6-family prefill sweep **`367/403 (91.1%)`** (`0` regressions, `0` `draft_export`, `196` unique ATen ops, `249.8s`); 8-matrix multi-mode sweep (`217.0s`, `2` `draft_export` in `vlm:vision` [`hy_v4_vl`, `video_llama_3`], `0` in all other 7 matrices, `0` crashes): `causal-lm:decode` `178/204 (87.3%)`, `vlm:vision` **`81/106 (76.4%; +23; 81/99 = 81.8% w/ vision config)`**, `seq2seq:decoder` `22/38 (57.9%; 22/25 = 88.0%)`, `seq2seq:encoder` **`34/38 (89.5%; +6; 34/37 = 91.9%)`**, `seq2seq:all` **`32/38 (84.2%; +6; 63 graphs)`**, `speech:decoder` `9/22 (40.9%; 9/12 = 75.0%)`, `speech:encoder` **`17/22 (77.3%; +5; 17/20 = 85.0%)`**, `speech:all` **`16/22 (72.7%; +5; 31 graphs)`**; verified `ruff` `0` errors, style/leak audit (`tabs=0`, `unwraps=0`, `leaks=[]`, `other=False`, `inv_lines=672`), full `pytest` **`78/78`** (`103.21s`), Rust `cargo test --features cli` **`24/24`** (`29s`), live HF `smoke` **`13/13 PASS`** (`107.8s`, zero drift), plus live HF spot-checks `zai-org/GLM-4.1V-9B-Thinking` (`vision`, `L=1/24`, `892.50M`, `miss=0`), `ibm-granite/granite-speech-3.3-2b` (`encoder`, `L=2/16`, `439.98M`, `miss=0`), `nvidia/audio-flamingo-3-hf` (`encoder`, `L=1/32`, `636.97M`, `miss=0`), and `google/pix2struct-base` (`vision`, `L=1/12`, `91.84M`, `miss=9` legacy prefix) all `export_non_strict` / `dyn=False` PASS

## v0.13: Ground-Truth Verification Summaries & Model Atlas Alignment

> Post-`v0.12.0` baseline already on `main` (`e04b8c1`): `decoder.embed_tokens.weight` tied safetensors audit fix (`8daee5f`) and refreshed `37`-case live HF calibration matrix (`e04b8c1`, `35` positive / `62` graphs + `2` negative, `lerobot_vqbet` `175` ops / `3,843,863,168` FLOPs + `t5_small`, `glm4_1v_9b_vision`, `granite_speech_3_3_2b_enc`, `audio_flamingo_3_enc`). All `v0.13` fields below remain strictly additive & optional under `schema_version = 1`.

- [x] **T71** *(DONE)*: Add MoE active parameter counts & functional `param_breakdown` to `GraphSummary` — (`c79ae50`) added optional `active_param_count_excl_embedding`, `active_param_count_incl_embedding`, and 9-bucket `ParamBreakdown` (`total() == full_param_count`, sub-layer norms in `norm`, `shared_expert_gate` in `moe_shared`, order-independent tied `embedding` dedup, untied Seq2Seq head prefixing) across `schema.py` / `meta_loader.py` / `diffusers_loader.py` / `lerobot_loader.py` / `tracer.py` / `__init__.py`, plus `_get_num_experts_per_tok` aliases; verified `ruff` clean, `test_tracer.py` + `test_schema.py` **`17/17`**, `test_diffusers.py` + `test_lerobot_vla.py` **`13/13`**, and live `deepseek-ai/DeepSeek-V3` (`full=671,026,404,352`, `active_excl_emb=36,625,603,584`, `active_incl_emb=37,552,282,624`, `other=0`)
- [x] **T72** *(DONE)*: Add context, RoPE scaling & KV-cache geometry summaries to `ModelMetadata` / `GraphSummary` — (`60da647`) added optional `max_position_embeddings`, `rope_theta`, and normalized `rope_scaling` (`rope_parameters` / YaRN `factor`, `mscale` / nested per-layer maps, omitting trivial default) on `ModelMetadata`, plus batch-1 normalized decode `kv_cache: KvCacheSummary` (`standard_kv` | `mla_compressed` | `linear_state` | `hybrid`, derived from traced `past_*` inputs + `layer_folding.mappings`) in `schema.py` / `meta_loader.py` / `tracer.py` / `__init__.py`; verified `ruff` clean, `test_context_rope_and_kv_cache_summaries` PASS (`qwen3` GQA + `batch_size=2` invariance, `deepseek_v3` MLA `576` elems/L/tok `8.58 GiB` @ 128K, `qwen3_5` hybrid GDN, `gemma4` heterogeneous + KV-shared, `gpt2`, pure `linear_state`), and live `deepseek-ai/DeepSeek-V3` decode (`163840`, `rope_theta=10000.0`, `yarn factor=40`, `35136` elems/tok, `70272` B/tok)
- [x] **T73** *(DONE)*: Add per-extra-layer parameter/byte stats & `index.json` size-mismatch ratio to `SafetensorsAudit` — (`e9cf4b7`) added optional `ExtraLayerStat` (`extra_layer_stats`: `layer_index`, `prefix`, `tensor_count`, `non_aux_param_count`, `bytes`, `dtype_breakdown` excluding quant aux tensors) and `index_size_mismatch_ratio` (populated only when `all_shards_parsed=True`, `index_total_size` present, `total_bytes > 0`, and `|ratio - 1| > 0.01`) in `schema.py` / `repo_probe.py` / `__init__.py`; verified `ruff` clean, `test_repo_probe.py` **`8/8`** (MTP extra layer, `2.0x` inflated index, exact / `0.5%` tol / single-file / partial-shard `None` checks), and live `deepseek-ai/DeepSeek-V3` (`163/163` shards, `model.layers.61` `788` non-aux tensors, `13,463,426,304` params / `15,421,418,496` B, `ratio=1.988256`)
- [x] **T74** *(DONE)*: Sync Rust `llm-dag-tracer-rs` schema, `validate --strict-export`, and `inspect` JSON output — (`aaac42b`) mirrored `ExtraLayerStat`, `KvCacheKind`, `KvCacheSummary`, `ParamBreakdown`, and all optional `v0.13` fields with `#[serde(default)]` under `#[serde(deny_unknown_fields)]` in `rust/src/schema.rs` / `rust/src/lib.rs` (plus `param_breakdown.total() == full_param_count` invariant check), added `validate --strict-export` (rejects `draft_export` with exit `1`, reports `export_strategy` in `--json`), and surfaced active params / `ctx` / `kv` / `index_size_mismatch_ratio` / `extra_layer_stats` in `rust/src/bin/llm-dag-tracer.rs`, `cli.py`, and `exporter.py`; verified `wasm32-unknown-unknown --no-default-features`, `cargo fmt`, `clippy --all-targets --features cli -D warnings`, Rust **`26/26`** (incl. legacy v1 JSON compat, `param_breakdown` conservation failure, reverse-validated `--strict-export`, and exact `json_schema_matches_rust_contract_exactly`), `ruff`, and `test_exporter_cli.py` **`12/12`**
- [x] **T75** *(DONE)*: Fix remote `--no-enrich` repository dispatch for non-`transformers` repos — (`16ebcfa`) deleted local-only `_is_local_special_repo_source` (`tracer.py` `+28/-39` net `-11` LOC) so remote & local `diffusers` / `lerobot` / `peft_adapter` repos always classify via lightweight `probe_repository` while `enrich=False` skips `enrich_graph_ir`, safetensors Range reads (incl. `adapter_model.safetensors`), co-located `adapter_config.json`, `preprocessor_config.json`, and offline enrichment warnings (`peft_adapter` reads only `adapter_config.json` when `--base-model` is unset); verified `ruff` clean, `test_repo_probe.py` **`9/9`**, and live `lerobot/vqbet_pusht` (`enrich=False`: `175` ops, `3,843,863,168` FLOPs, `enrichment=None`)
- [x] **T76** *(DONE)*: Pass full `v0.13` verification gates, live HF `--suite full`, and refresh docs — documented `v0.13` additive verification summaries (`active_param_count_*`, `param_breakdown`, `max_position_embeddings`, `rope_theta`, `rope_scaling`, `kv_cache`, `extra_layer_stats`, `index_size_mismatch_ratio`, `validate --strict-export`) and `full_flops` execution-path semantics (`transformers` actual forward vs matrix-absorbed engines) in `README.md`; verified `ruff` `0` errors, full `pytest` **`83/83`** (`107.62s`), Rust `fmt --check` / `wasm32` (`0.82s`) / 3-feature `clippy -D warnings` (`--no-default-features`, default `pyo3`, `--features cli`) / `cargo test --features cli` **`26/26`**, style & unwrap audit (`0` tabs, `0` non-test `unwrap`/`expect`), reinstalled `~/.cargo/bin/llm-dag-tracer` (`release 6.52s`, `0` warnings), live HF `--suite full` **`37/37 PASS, 0 FAIL, 0 SKIP`** (`303.0s`, zero drift; `62` graphs incl. pure-Rust `param_breakdown.total() == full_param_count` invariant), and 4-model standalone CLI cross-check (`deepseek-ai/DeepSeek-V3`, `Qwen/Qwen3-30B-A3B`, `Qwen/Qwen3.5-2B`, `google-t5/t5-small` — all `other=0`, `miss=0`, `validate --strict-static --strict-export` PASS in `35s`)

## v0.14: Calibration Metric Locking & Compact L3 Atlas Evidence

- [x] **T77** *(DONE)*: Delete merged `feat/refresh-hf-calibration-matrix` branch, extend `scripts/calibrate.py` to enforce `validate --strict-export` and lock `v0.13` summary fields (`active_param_count_*`, `max_position_embeddings`, `rope_theta`, `kv_cache_*`, `index_size_mismatch_ratio`, `extra_layer_count`), add offline drift-detection test, and refresh `calibration/hf_matrix.json` via live `--suite full` — deleted `feat/refresh-hf-calibration-matrix` (`e04b8c1`), added `build_validate_args` (`--strict-export`) & float-safe `compare_baseline` in `scripts/calibrate.py`, verified `test_calibrate_script_locks_v013_metrics_and_strict_export` (`1 passed`), and captured all 10 new fields across `37/37 PASS, 0 FAIL, 0 SKIP` (`284.9s`) in `calibration/hf_matrix.json`
- [x] **T78** *(DONE)*: Add strictly additive `TraceConfig.{tracer_version, torch_version, transformers_version}` and `OpNode.repeat_count` (preserving `schema_version = 1`), sync Rust `llm-dag-tracer-rs` schema & invariants, and extend pure-Rust `llm-dag-tracer inspect` to emit compact `dag_trace.summary.json` (multi-IR bundle, scaled Top-N FLOPs ops w/ `file:line`, `op_counts`, `dtype_breakdown`, weight status counts + samples, `tokenizer`/`generation`/`preprocessor` summaries, and CLI provenance) — synced `schema.py` / `tracer.py` / `rust/src/schema.rs` (`repeat_count == 0` rejection & `sum(flops * repeat_count) == full_flops` conservation while keeping legacy v1 JSON compatible), extended `llm-dag-tracer inspect --atlas-summary` (`--top-ops`, `--sample-weights`, `--cli-command`, `-o`, local path redaction, heterogeneous `layers.*` FLOPs aggregation); verified `ruff` clean, `cargo fmt --check`, `wasm32`, 3-feature `clippy -D warnings`, and Rust **`27/27`** (`5` unit + `8` CLI + `14` PyO3)
- [x] **T79** *(DONE)*: Pass full Python + Rust offline gates, reinstall `~/.cargo/bin/llm-dag-tracer`, update `README.md`, and run live HF `--suite smoke` verification against refreshed baselines — documented `inspect --atlas-summary` in `README.md`, verified `ruff` `0` errors, full `pytest` **`84/84`** (`108.28s`), Rust `fmt --check` / `wasm32` (`0.89s`) / 3-feature `clippy -D warnings` / `cargo test --features cli` **`27/27`**, reinstalled `~/.cargo/bin/llm-dag-tracer` (`release 7.21s`, `0` warnings), and passed live HF `--suite smoke` **`13/13 PASS, 0 FAIL, 0 SKIP`** (`102.8s`, all 23 locked metrics incl. `v0.13` summaries + `--strict-static --strict-export` + `repeat_count` FLOPs conservation)
- [x] **T80** *(DONE)*: Add zero-weight ModelScope URL / `modelscope:<owner>/<repo>[@rev]` hub support in `repo_probe.py`, `lerobot_loader.py`, and `tracer.py` (API file list + 1-level `diffusers` subdirs, JSON download, HTTP `Range` safetensors header read, zero weight download) plus actionable diagnostic for custom standalone `config.json` repos lacking `model_type` — added `parse_modelscope_source`, `_list_modelscope_files`, `_read_modelscope_safetensors_header` (reusing shared `_parse_safetensors_header_bytes`), `materialize_modelscope_config_dir` (for opt-in `trust_remote_code` `auto_map`), switched `lerobot_loader` to `read_repo_json`, and added `_missing_model_type_keys` guidance pointing to `trace_nn_module`; verified `test_repo_probe.py` **`10/10`** (`3.83s`) & `ruff` clean
- [x] **T81** *(DONE)*: Expose generic `trace_nn_module` Python API in `tracer.py` / `__init__.py` (reusing `_export_program`, `_extract_graph_ir`, `compute_param_stats`, optional representative folding, and zero-weight `enrich_graph_ir` safetensors auditing for any external PyTorch `nn.Module` on `meta`) with offline unit tests — added `trace_nn_module` (`tracer.py`) and exported `trace_nn_module` / `init_params_on_meta` / `move_buffers_to_meta` / `parse_modelscope_source` (`__init__.py`), enforcing `param_breakdown.total() == full_param_count`; verified `test_trace_nn_module_with_folding_and_safetensors_audit` (`1 passed`, `2.38s`) & `ruff` clean
- [x] **T82** *(DONE)*: Verify live zero-weight tracing of `https://www.modelscope.cn/models/GensPI/Motubrain2.0-Base` using upstream `shengshu-ai/Motubrain-2.0` on `meta` (`19,524,181,095` params, `619/619` `missing=0`, pure-Rust `validate --strict-static --strict-export` + `inspect --atlas-summary` in scratch), pass full Python + Rust gates, update `README.md`, and reinstall `~/.cargo/bin/llm-dag-tracer` — verified `WorldActionModel` (4 block archetypes across 24L: `export_non_strict`, `dyn=False`, `1146` ops, `1543` edges, `2.423 TFLOPs`, `19,509,501,031` trainable + `14,680,064` `null_text` buffer = exact `19,524,181,095` across `619` BF16 tensors / `39,048,362,190` B via Range read, `matched=120, missing=0`, `warnings=[]`, pure-Rust `validate --strict-static --strict-export` + zero-leak `13.2 KiB` `dag_trace.summary.json` in scratch); verified CLI live actionable error on `GensPI/Motubrain2.0-Base` and live HF-gated unlock via `modelscope:LLM-Research/gemma-3-27b-it` (`decode`, `62->2` L, `299` ops, `27,009,346,304` params, `other=0`, `missing=0`); documented ModelScope sources & `trace_nn_module` in `README.md`; verified `ruff` clean, `pytest` **`86/86`** (`112.58s`), Rust `cargo test --features cli` **`27/27`** (`27s`), and reinstalled `~/.cargo/bin/llm-dag-tracer`
- [x] **T83** *(DONE)*: Align `DecodeWrapper` primary output extraction with `PrefillWrapper` in `meta_loader.py` (`logits` -> `last_hidden_state` -> `Tensor` -> `out[0]`), unlocking `*TextModel` VLM `text:decode` architectures (`qwen2_5_vl`, `qwen3_vl*`, etc.) with offline regression test and live `Qwen/Qwen2.5-VL-72B-Instruct` decode verification — extracted shared `_extract_primary_output_tensor` (`+13/-9`, `+4` net LOC); verified `test_decode_wrapper_supports_base_model_output_without_logits` (`qwen2_vl`/`qwen2_5_vl`/`qwen3_vl` exact `0`-diff folded param & FLOPs parity, `11.64s`), `ruff` clean, and live `Qwen/Qwen2.5-VL-72B-Instruct --component text --mode both` (`decode`: `80->1` L, `116` ops, `140.76 GFLOPs`, `standard_kv` `163,840` elems/tok, `38/38` shards, `missing=0`, pure-Rust `validate --strict-static --strict-export` PASS)
- [x] **T84** *(DONE)*: Support 1-based `ple_layer_ids` representative folding & remapping, PLE `conv_states` (`state_idx=1,2`) decode cache binding, and `ngram_embedding`/`ple_embedding` bucket classification in `meta_loader.py` (`qwen4_moe` / `qwen4_exp`), with offline unfolded parity + decode test and live `Qwen/Qwen4-35B-A3B` verification (`55,518,065,792` exact params, `missing=0`) — isolated each 1-based `ple_layer_ids` layer into `:ple=<pos>` (`repeat=1`), remapped `traced_cfg.ple_layer_ids` preserving order, bound PLE `state_idx=1` (`short_conv`) & `state_idx=2` (`int64` n-gram token history, keeping `layer.dtype` on `state_idx=0` and avoiding 3x duplicate GDN slots), added `ple_embedding`/`ngram_embedding` to `_EMBEDDING_TOKENS`, and added `*.shard_*.weight` split-embedding matching (`fused_or_packed`, honest `None` bytes on partial headers) in `repo_probe.py`; verified `test_ple_layer_ids_folding_remapping_and_decode_cache` (`[2]`/`[5]`/`[2, 6]` `prefill`+`decode` exact `0`-diff params/FLOPs/KV+fixed_state bytes) + `test_sharded_weight_audit_matches_split_ngram_embedding`, `ruff` clean, and live `Qwen/Qwen4-35B-A3B` (`HF` `prefill`+`decode` & `modelscope:Qwen/Qwen4-35B-A3B` `decode`: `40->3` L, `55,518,065,792` exact params, `3,323,425,920` active excl-emb, `20,989,018,112` `embedding`, `hybrid` KV `10,240` elems/tok + `65,028,112` B fixed, `matched=82, fused_or_packed=1, tied=1, missing=0`, pure-Rust `validate --strict-static --strict-export` PASS)
- [x] **T85** *(DONE)*: Add opt-in `--suite modelscope` live calibration suite to `scripts/calibrate.py` and `calibration/hf_matrix.json` covering zero-weight `modelscope:` LLM, HF-gated VLM decode, HF-gated Diffusers `model_index.json`, and missing-`model_type` negative diagnostic, with offline unit test and live baseline capture — added `modelscope` choice & filter in `scripts/calibrate.py` (keeping HF `smoke`/`full` pure), added 5 cases (`ms_llama3_1_8b`, `ms_gemma3_27b_text`, `ms_qwen4_35b_a3b`, `ms_sd3_5_large`, `ms_neg_motubrain2` — `11` positive graphs + `1` negative), verified `test_calibrate_script_locks_v013_metrics_and_strict_export` (`2.35s`), `ruff` clean, and captured live baselines **`5/5 PASS, 0 FAIL, 0 SKIP` in `64.3s`** (all `export_non_strict`, `dyn=False`, `missing=0`, `--strict-static --strict-export`)
- [x] **T86** *(DONE)*: Capture reproducible `vlm:text:decode` matrix into `calibration/multimode_sweep.md`, update `README.md`, bump `0.13.0 -> 0.14.0` (`pyproject.toml`, `rust/Cargo.toml`, `uv.lock`), pass full Python + Rust offline gates + reinstall `~/.cargo/bin/llm-dag-tracer`, run live HF `smoke` + `modelscope` calibration, and fast-forward merge into local `main` — recorded `vlm:text:decode` **`83/106 (78.3%, +20 unlocked by T83, dyn=0, draft=0, no_logits=0, 0 crashes, 75.0s, cache_len=8)`** in `calibration/multimode_sweep.md`, updated `README.md` (`--suite modelscope`, `--strict-export`, `vlm:text:decode`), bumped `0.13.0 -> 0.14.0` (`pyproject.toml`, `src/llm_dag_tracer/__init__.py`, `rust/Cargo.toml`, `uv.lock` offline `89` pkgs); verified `ruff` `0` errors, `pytest` **`89/89`** (`146.73s`), Rust `fmt --check` / `wasm32` (`1.01s`) / 3-feature `clippy -D warnings` / `cargo test --features cli` **`27/27`** (`29s`), style audit (`51` tracked files, `tabs=[]`, `unwraps=[]`, `leaks=[]`), reinstalled `~/.cargo/bin/llm-dag-tracer` (`0.14.0`, `7.95s`), and passed live HF `smoke` **`13/13 PASS`** (`114.5s`) + `modelscope` **`5/5 PASS`** (`61.9s`) with zero drift; fast-forward merged into local `main` (unpushed, untagged)

## v0.15: Operator FLOPs Hardening, Subprocess Sweep & Offline Real-Config Fixtures

> Note: `v0.14.0` (`78fdc68`) was tagged and pushed to `origin` right after `T86`.

- [x] **T87** *(DONE)*: Fix `aten.matmul` `1D @ 2D/ND` FLOPs (`0 -> 2 * out_numel * K`) and add analytic `2 * MACs` FLOPs for `aten.lstm.input` in `tracer.py` (recovering missing `21.1%` EnCodec FLOPs), add exhaustive per-branch `_estimate_op_flops` micro-calibration tests vs `FlopCounterMode` (incl. full-model EnCodec parity) in `tests/test_calibration_offline.py` — added `1D @ 2D/ND` matmul (`+2` LOC) and `aten.lstm.input` (`+19` LOC, supporting multi-layer/nobias/`batch_first`/bidirectional/`proj_size`/unbatched 2D) in `tracer.py`; added `test_all_estimate_op_flops_branches_against_flop_counter_mode` (`24` `FlopCounterMode` cases in both `module` & `aten` + `3` vector dot/mv + dynamic `-1` guards) & upgraded `EnCodec` decoder assertion to full-model Conv+LSTM `0`-diff parity (`test_calibration_offline.py` + `test_audio.py` `17/17` passed, `ruff` clean)
- [x] **T88** *(DONE)*: Add `--subprocess` / `--workers` crash-isolated execution and `--check-fold-parity` (`--parity-max-layers`) unfolded param/FLOPs conservation checking to `scripts/sweep_transformers.py`, with offline unit tests and live subprocess verification of `vlm:text:decode` (`106` archs, `0` crashes) — extracted `_trace_single_entry` + hidden `--_worker-spec` (`__SWEEP_RESULT__` marker) + `_parse_worker_subprocess_result` (`crashes` classification) + `ThreadPoolExecutor` worker pool + `fold_parity` summary & `## Fold Parity Issues` markdown table; verified `test_sweep_transformers_subprocess_and_fold_parity` (`1 passed`, `5.48s`), `ruff` clean, full `vlm:text:decode --subprocess --workers 6` (`83/106 PASS`, `non_strict=83, draft=0, dyn=0, crashes=0` in `68.3s`), and `vision --check-fold-parity` (`39/42 PASS`, `parity=14/14`, `mismatch=0, err=0, skip=0` in `26.1s`)
- [x] **T89** *(DONE)*: Add compact offline real-style `config.json` regression fixtures (`tests/fixtures/configs/`) for zero-arg `Config()` default-failure architectures (verifying static export, `param_breakdown`/`repeat_count` conservation, and folded vs unfolded `0`-diff parity), dynamically source `SUPPORTED_LEROBOT_POLICIES` in `scripts/sweep_transformers.py`, and sync `calibration/supported_ops_and_architectures.md` & `README.md` — added 8 tiny offline JSON configs (`deepseek_v2`, `lfm2_moe`, `nemotron`, `dots1`, `esm`, `glm4v`, `glm4v_moe`, `qwen3_omni_moe_thinker`), `15` `prefill`/`decode` pairs (`30` traces) verified in `10.89s` (`export_non_strict`, `dyn=False`, `param_breakdown` & `repeat_count` exact conservation, `7/7` `decode` `kv_cache`, `15/15` `0`-diff FLOPs, `14/14` `0`-diff params + exact `-12` locked on `esm` unused `contact_head.regression.weight`); sourced `SUPPORTED_LEROBOT_POLICIES` dynamically (`8` policies incl. `tdmpc`/`xvla`) and added `aten.lstm.input` in `sweep_transformers.py`, `supported_ops_and_architectures.md`, and `README.md` (`ruff` clean)
- [x] **T90** *(DONE)*: Refresh affected live calibration baselines (`encodec_24khz`, `musicgen_small` LSTM FLOPs & `binary_version`) via `scripts/calibrate.py --suite full` + `--suite modelscope`, and pass full Python + Rust offline verification & hygiene gates — verified read-only HF `--suite full` (`35/37 PASS`, `298.6s`) showing exact analytic 2-layer LSTM `full_flops` deltas ONLY on `encodec_24khz` (`+629,145,600` enc `2,389,708,800 -> 3,018,854,400`, dec `2,350,387,200 -> 2,979,532,800`) and `musicgen_small` (`+1,677,721,600` enc `6,202,163,200 -> 7,879,884,800`, dec `6,097,305,600 -> 7,775,027,200`), updated those 2 baselines + `binary_version` (`0.14.0`) in `calibration/hf_matrix.json` and re-verified `2/2 PASS` (`23.7s`, effective `37/37` HF); ModelScope `--suite modelscope` **`5/5 PASS`** (`100.7s`); `ruff check` `0` errors; `pytest` **`92 passed`** (`156.65s`); Rust `cargo test --features cli` **`27 passed`** (`5` unit + `8` CLI + `14` PyO3, `28s`, `rust/` untouched); hygiene audit **`59` tracked files, `tabs=[]`, `unwraps=[]`, `leaks=[]`**
- [x] **T91** *(DONE)*: Fix all 3 generic fold-parity archetype gaps surfaced by the 6-family + non-default component audit in `meta_loader.py` (`global_attn_indexes` detection & `(list, tuple)` remapping for SAM-style ViTs `got_ocr2`/`pp_formulanet`, `idx == 0` `_layer0` isolation for `zaya`/`inkling2`/`inkling2_text`, and `idx == total_layers - 1` `_last_layer` isolation for `gpt_neox_japanese`) with TDD offline folded-vs-unfolded parity tests in `tests/test_meta_loader.py` and re-verification across all audited matrices — added `+24/-7` (`+17` net) LOC in `meta_loader.py` & `test_fold_parity_global_attn_indexes_layer0_and_last_layer` in `tests/test_meta_loader.py`; verified `tests/test_meta_loader.py` `20/20` passed (`95.96s`), default-config `0`-diff param+FLOPs on `gpt_neox_japanese` (`2/32`), `got_ocr2` (`2/12`), `pp_formulanet` (`2/12`), `>32L` meta param parity `75/75 OK` (`0` mismatch), and `vlm:vision` meta param parity `86/86 OK` (`0` mismatch); `ruff` clean
- [x] **T92** *(DONE)*: Document the full 6-family + non-default component fold-parity audit results and root-cause triage of the remaining `count >= 2` failure clusters (`qwen4_exp*`, `dbrx`, `blt`, `gemma4_unified_assistant`, `xlstm`, `minicpm*`) in `calibration/multimode_sweep.md` — recorded the `500/500` exportable fold-parity audit table (`254/254` `<=32L` full param+FLOPs + `75/75` `>32L` + `86/86` `vlm:vision` + `56/56` `seq2seq` + `29/29` `speech`), `inkling2_text` `block_states` residual note, `T91` summary bullet, and exact upstream/singleton root causes for all `9` probed `count >= 2` failure-cluster models (no fragile monkey-patches)
- [x] **T93** *(DONE)*: Bump version `0.14.0 -> 0.15.0` (`pyproject.toml`, `src/llm_dag_tracer/__init__.py`, `rust/Cargo.toml`, `uv.lock`), pass full Python + Rust offline verification & hygiene gates (`ruff`, `pytest`, `cargo fmt`, `wasm32`, 3-feature `clippy -D warnings`, `cargo test --features cli`), reinstall `~/.cargo/bin/llm-dag-tracer`, and run live HF `smoke` calibration (refreshing `binary_version` in `calibration/hf_matrix.json`) — bumped `0.14.0 -> 0.15.0` across `pyproject.toml`, `__init__.py`, `rust/Cargo.toml`, `uv.lock` (`89` pkgs offline), and `.venv` editable metadata; verified `ruff check` `0` errors, `pytest` **`93 passed`** (`166.77s`), Rust `fmt --check` / `wasm32` (`0.97s`) / 3-feature `clippy -D warnings` (`1.05s`/`1.06s`/`1.33s`) / `cargo test --features cli` **`27 passed`** (`30s`), hygiene audit (`59` tracked files, `tabs=[]`, `unwraps=[]`, zero real path leaks), reinstalled `~/.cargo/bin/llm-dag-tracer` (`0.15.0`, `7.67s`), and verified live HF `--suite smoke` **`13/13 PASS`** (`106.7s`, zero drift, updated `binary_version` in `calibration/hf_matrix.json`)

## v0.16: Hub Token Env Support, Florence-2/X-VLA Safetensors Alignment & New LeRobot Loaders

- [x] **T94** *(DONE)*: Add unified Hugging Face (`HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` / `HUGGINGFACE_HUB_READ_TOKEN`) and ModelScope (`MODELSCOPE_API_TOKEN` / `MODELSCOPE_READ_TOKEN`) token resolution in `repo_probe.py`, `meta_loader.py`, and `scripts/calibrate.py` (with `Authorization: Bearer` header for ModelScope and graceful `SKIP` for unapproved `baseline=null` gated cases), plus offline unit tests — added `resolve_hf_token`, `resolve_modelscope_token`, and `_modelscope_headers` in `repo_probe.py`, forwarded HF token into `HfApi`/`hf_hub_download`/`AutoConfig.from_pretrained`, and added `has_hf_auth`/`is_gated_access_denied` in `scripts/calibrate.py`; verified `test_repo_probe.py` **`11/11`**, `test_calibrate_script*` **`2/2`**, `ruff` clean, and live `llm-dag-tracer extract meta-llama/Llama-3.1-8B-Instruct` directly via `HUGGINGFACE_HUB_READ_TOKEN` (`missing=0`, `warnings=[]`)
- [x] **T95** *(DONE)*: Support legacy vendored Florence-2 -> native `transformers.models.florence2` safetensors key mapping & shared/encoder embedding tie check in `repo_probe.py` (fixing `lerobot/xvla-base` `missing=417 -> 0`), with offline unit tests and live `lerobot/xvla-base` verification — added `_LEGACY_FLORENCE2_KEY_RULES` (13 deterministic inverse rules covering DaViT convs/blocks, `multi_modal_projector`, and `language_model.model.*`) and `.shared.weight` <-> `.encoder.embed_tokens.weight` reverse-tie detection in `repo_probe.py`; verified `test_repo_probe.py` **`12/12`**, `ruff` clean, and live `lerobot/xvla-base` & `lerobot/xvla-libero` **`matched=449, tied=1, missing=0`**
- [x] **T96** *(DONE)*: Add zero-weight `meta` loaders & representative layer folding for `lingbot_va` (`WanTransformer3DModel` video + action dual streams) and `pi0_fast` (`PI0FastPaliGemma` SigLIP + Gemma 2B FAST action token model) in `lerobot_loader.py` (`8 -> 10` supported policies), with offline folded-vs-unfolded parity tests and live HF `missing=0` verification — added `_LingBotVaWrapper`, `_Pi0FastModelHolder`/`_Pi0FastWrapper`, path-qualified `lookup_folded_repeat` (`vision_tower/layers|...` vs `language_model/layers|...`) in `schema.py`/`tracer.py`/`repo_probe.py`, and `lerobot_loader.py` folding (`8 -> 10` policies); verified `test_lerobot_vla.py` **`6/6`** (incl. exact `0`-diff param+FLOPs on `lingbot_va` and distinct `27`/`18` repeats on `pi0_fast`), `ruff` clean, and live HF `lerobot/lingbot_va_libero_long` (`5.09B`, `10,177,745,340` B exact byte parity, `missing=0`), `lerobot/pi0fast-libero` (`3.45B`, `7,729,724,352` B exact byte parity, `missing=0`), and `lerobot/pi0fast-base` (`matched=34, tied=1, missing=0`), all pure-Rust `validate --strict-static --strict-export` PASS
- [x] **T97** *(DONE)*: Update `calibration/hf_matrix.json` (capture HF `gated_sd3_5_large` + `gated_llama3_1_8b`, ModelScope `ms_flux_schnell` + `ms_stable_audio_open`, and live LeRobot `lerobot_xvla` + `lerobot_lingbot_va` + `lerobot_pi0_fast`), sync `README.md` & `calibration/supported_ops_and_architectures.md`, and pass full Python, Rust, hygiene, and live calibration gates — captured all 7 new live baselines (`20` graphs, all `export_non_strict`, `dyn=False`, `missing=0`, pure-Rust `validate --strict-static --strict-export`) in `calibration/hf_matrix.json`; synced `README.md` & `calibration/supported_ops_and_architectures.md`; verified `ruff check` `0` errors, `pytest` **`97 passed`** (`168.82s`), Rust `fmt --check` / `wasm32` (`0.07s`) / 3-feature `clippy -D warnings` (`0.68s`/`0.60s`/`1.11s`) / `cargo test --features cli` **`27 passed`** (`28s`), hygiene audit (`59` tracked files, `tabs=[]`, `unwraps=[]`, zero real path leaks), and read-only live calibration: HF `smoke` **`13/13 PASS`** (`105.0s`), HF `gated` **`2/4 PASS, 0 FAIL, 2 SKIP`** (`28.9s`), `modelscope` **`7/7 PASS`** (`83.4s`), and new LeRobot `full` cases **`3/3 PASS`** (`18.5s`) with zero drift
- [x] **T98** *(DONE)*: Capture the remaining `2` HF gated calibration baselines (`black-forest-labs/FLUX.1-schnell` and `stabilityai/stable-audio-open-1.0`) in `calibration/hf_matrix.json`, verify `--suite gated` **`4/4 PASS, 0 FAIL, 0 SKIP`** read-only with exact HF vs ModelScope parity, and update `README.md` & `TODOs.md` — captured `gated_flux_schnell` (`5` graphs, `11.89B`, `missing=0`) & `gated_stable_audio_open` (`4` graphs, `1.06B`, `missing=0`) in `calibration/hf_matrix.json` (`60.0s`); verified read-only `--suite gated` **`4/4 PASS, 0 FAIL, 0 SKIP`** (`51.9s`, zero drift, `17` graphs all `export_non_strict`/`dyn=False`/`missing=0`) and **`100%` exact 391/391 metric parity** across all 4 mirrored HF vs ModelScope pairs (`FLUX.1-schnell`, `SD3.5-large`, `stable-audio-open-1.0`, `Llama-3.1-8B-Instruct`); updated `README.md` & cleared gated baselines from Deferred
- [x] **T99** *(DONE)*: Bump version `0.15.0 -> 0.16.0` (`pyproject.toml`, `src/llm_dag_tracer/__init__.py`, `rust/Cargo.toml`, `uv.lock`, `.venv`, `calibration/hf_matrix.json`), reinstall `~/.cargo/bin/llm-dag-tracer`, and pass release verification gates — bumped `0.15.0 -> 0.16.0` offline (`uv lock --offline` `89` pkgs in `45ms`), synced editable `.venv`, reinstalled `~/.cargo/bin/llm-dag-tracer` (`0.16.0`, `7.45s`), and verified `ruff` `0` errors, `cargo fmt --check` / `wasm32` (`0.91s`) / 3-feature `clippy -D warnings` / `cargo test --features cli` **`27 passed`** (`32s`), and `pytest` sanity **`30 passed`** (`14.86s`, full `97/97` verified in `T97`)

## v0.17: Bug Fixes, Session Caching, Deep Validation & Pure-Rust CLI Workflows

- [x] **T100** *(DONE)*: Fix multi-stack path-qualified folding export & Rust/Python summary parity — resolved `parent/token|...` mappings in `exporter.py` (`_build_layer_group_attributes`, fixing `pi0_fast` `vision_tower` vs `language_model` overwrite), added `namespace` disambiguation to `lookup_folded_origin` (`schema.py` / `repo_probe.py`) & `compute_param_stats` (`meta_loader.py`), synced Rust `FOLDABLE_LAYER_TOKENS` / `NON_FOLDED_PARENT_MARKERS` with `schema.py`, and added `prep`/`vprep`/`gen` summary lines in `rust/src/bin/llm-dag-tracer.rs` & `cli.py`; verified `pytest` `22/22` (`test_schema` + `test_lerobot_vla` + `test_exporter_cli`), `ruff` clean, `cargo fmt --check`, `clippy -D warnings`, and Rust CLI parity test PASS
- [x] **T101** *(DONE)*: Add request-scoped `_RepoSessionCache` across `repo_probe.py`, `meta_loader.py`, `tracer.py`, `__init__.py`, and `cli.py` to deduplicate `probe_repository`, `read_repo_json`, `load_config`, `load_adapter_info`, and `_RawSafetensorsData` (with partial-shard delta merging and zero global stale state) within a single `extract_bundle` / `trace_components` / `trace_model` / `discover_components` invocation — verified `test_repo_probe` + `test_exporter_cli` + `test_diffusers` **`33/33`** (`ruff` clean) and live timings: HF `DeepSeek-V3 --mode both` **`7.98s -> 4.75s`** (`probe=1, sf=1`), MS `Qwen4-35B-A3B --mode both` **`28.09s -> 6.16s`** (`probe=1, sf=1`), MS `FLUX.1-schnell --component all` **`42.57s -> 8.84s`** (`probe=1`, `vae` shared `sf=4`, all `missing=0`)
- [x] **T102** *(DONE)*: Harden pure-Rust `GraphIr::validate_invariants()` in `rust/src/schema.rs` (preserving `wasm32` & legacy v1 JSON backwards compatibility) with Kahn DAG acyclicity, `traced_flops` / `traced_activation_bytes` / `full_activation_bytes` / `op_counts` conservation, unique `weight.id` + static `WeightSpec.numel == prod(shape)`, `active_param_count` ordering, `kv_cache` per-layer sum, `layer_folding` repeat length, and `all_shards_parsed` `safetensors.dtype_breakdown` byte/tensor conservation — verified `cargo fmt --check`, `wasm32-unknown-unknown --no-default-features`, `clippy -D warnings`, Rust **`29/29`** (`6` unit + `9` CLI + `14` PyO3), and live 671B `deepseek-ai/DeepSeek-V3 --mode both` (`163/163` shards) PASS
- [x] **T103** *(DONE)*: Upgrade pure-Rust `llm-dag-tracer validate` CLI in `rust/src/bin/llm-dag-tracer.rs` to accept multiple paths (single-path JSON object / multi-path JSON array backwards-compatible; `-` restricted to single path with exit `2`) and add `--strict-weights` (reject `missing_traced_weights > 0`), `--strict-warnings` (reject non-empty `trace.warnings`), plus `missing_traced_weights_count` & `warnings_count` in `ValidationReport` — verified `cargo fmt --check`, `clippy -D warnings`, and Rust CLI validate tests **`3/3`** (`cli_validate_multi_file_and_strict_weights_warnings`, `cli_validate_strict_export_and_inspect_v013_summaries`, `cli_extract_stdin_stdout_validate_and_inspect_without_env`) PASS
- [x] **T104** *(DONE)*: Add pure-Rust zero-Python `llm-dag-tracer diff <LEFT> <RIGHT> [--json] [--compact] [--fail-on-drift]` subcommand in `rust/src/bin/llm-dag-tracer.rs` comparing two `graph_ir.json` files (metadata, core numeric metrics & 9-bucket `param_breakdown` deltas, active params, FLOPs, activation bytes, `kv_cache`, `op_counts` added/removed/changed, and `safetensors` bytes/dtypes/missing deltas) — verified `cargo fmt --check`, `clippy -D warnings`, and `cli_diff_identical_and_drifted_graphs` PASS (`0.03s`, zero Python init proven via bogus `--venv`)
- [x] **T105** *(DONE)*: Add zero-weight `llm-dag-tracer probe <REPO_OR_DIR> [--base-model] [--all-shards] [--trust-remote-code] [--json] [--compact]` subcommand (`probe_repository_report` + shared `parse_quantization_dict` in `repo_probe.py` / `meta_loader.py` / `__init__.py`, pure-Rust `wasm32`-clean `RepoProbeReport` in `rust/src/lib.rs`, `RepoKind::as_str` in `rust/src/schema.rs`, PyO3 bridge in `rust/src/ffi.rs`, and CLI in `rust/src/bin/llm-dag-tracer.rs`) inspecting repo kind, components, quantization, safetensors disk bytes/dtypes/shards across root & Diffusers subdirs, and auxiliary metadata without running `torch.export` (also supporting standalone `.safetensors` / GGUF / custom repos lacking `model_type`) — verified `test_repo_probe` **`14/14`**, `ruff` clean, `cargo fmt --check`, `wasm32`, `clippy -D warnings`, `cli_probe_json_and_human_reports` PASS, and 4 live spot-checks (`deepseek-ai/DeepSeek-V3` `641.29 GiB` `163/163` shards, `modelscope:GensPI/Motubrain2.0-Base` `36.37 GiB` `619` tensors, `lerobot/pi0fast-libero` `7.20 GiB`, `black-forest-labs/FLUX.1-schnell` `4` component checkpoints) PASS
- [x] **T106** *(DONE)*: Enhance pure-Rust `llm-dag-tracer inspect` in `rust/src/bin/llm-dag-tracer.rs` with multi-file support in human & `--json` modes (single-path object / multi-path array backwards-compatible) and readable terminal inspection flags (`--breakdown`, `--ops`, `--top-flops`, `--weights [all|missing|packed|tied]`, `--limit N`) + refreshed `examples/cli_usage.sh` showcasing `probe`, batch `validate`, `diff`, and terminal `inspect` — verified `cargo fmt --check`, `clippy -D warnings`, Rust inspect CLI tests **`5/5`**, and end-to-end `examples/cli_usage.sh` PASS (`23s`)
- [x] **T107** *(DONE)*: Harden `scripts/calibrate.py` with transient-network `--retries` (default `1`, retrying only `TimeoutExpired` and `is_transient_network_error` Hub/HTTP/socket errors, never deterministic validation/403/baseline drift) and `--strict-weights` enforcement in `build_validate_args` when `max_missing_weights == 0` — verified `test_calibrate_script*` **`3/3`** (`2.61s`) & `ruff` clean across `src/` + `tests/` + `scripts/`
- [x] **T108** *(DONE)*: Update `README.md`, bump version `0.16.0 -> 0.17.0` (`pyproject.toml`, `src/llm_dag_tracer/__init__.py`, `rust/Cargo.toml`, `uv.lock`, `.venv`, `calibration/hf_matrix.json`), reinstall `~/.cargo/bin/llm-dag-tracer` (`0.17.0`, `9.02s`), and pass full Python, Rust, hygiene, `examples/cli_usage.sh`, and live `smoke`/`modelscope`/`gated` calibration gates — verified `ruff` `0` errors, full `pytest` **`101 passed`** (`183.87s`), `cargo fmt --check`, `wasm32`, 3-feature `clippy -D warnings`, Rust **`33 passed`** (`6` unit + `13` CLI + `14` PyO3), hygiene audit (`59` tracked files, `0` tabs, `0` prod `unwrap`/`expect`, `0` real path leaks), `examples/cli_usage.sh` PASS (`26s`), and live calibration zero-drift PASS: HF `smoke` **`13/13`** (`88.9s`), `modelscope` **`7/7`** (`55.3s`), HF `gated` **`4/4`** (`39.8s`)

## v0.18: Pure-Rust Library APIs, Multi-Graph Directory Diff & Python CLI Parity

- [x] **T109** *(DONE)*: Extract pure-Rust `wasm32`-clean `atlas` summary & folded Top-N FLOPs aggregation library module (`rust/src/atlas.rs`) + `ExportStrategy::as_str` (`rust/src/schema.rs`), re-export from `rust/src/lib.rs`, delegate `rust/src/bin/llm-dag-tracer.rs` to library APIs, and add pure-Rust `--no-default-features` unit tests — extracted `AtlasSummary` / `AtlasSummaryOptions` / `aggregate_top_flops_ops` / `build_atlas_summary` / `normalize_folded_namespace` / `redact_source_file` with `Deserialize` round-trip support (`bin/llm-dag-tracer.rs` net `-534` LOC); verified `cargo fmt --check`, `wasm32-unknown-unknown`, `clippy -D warnings` (`--no-default-features` & `--features cli`), `cargo test --no-default-features` **`10/10`**, and CLI inspect tests **`5/5`** PASS
- [x] **T110** *(DONE)*: Extract pure-Rust `wasm32`-clean `diff` library module (`rust/src/diff.rs`) with typed `OpChangeStatus` (`Deserialize`-capable, byte-identical JSON), single-graph `diff_graphs`, and multi-graph set `diff_graph_sets` pairing by `{component}:{mode}` (rejecting duplicate keys), re-export from `rust/src/lib.rs`, and add pure-Rust `--no-default-features` unit tests — added `DiffReport` / `OpChangeStatus` / `DirectoryDiffReport` / `diff_graphs` / `diff_graph_sets` / `graph_pair_key` in `rust/src/diff.rs` and delegated `rust/src/bin/llm-dag-tracer.rs` (`-477` net LOC); verified `cargo fmt --check`, `wasm32-unknown-unknown`, `clippy -D warnings` (`--no-default-features` & `--features cli`), `cargo test --no-default-features` **`14/14`**, and `cli_diff_identical_and_drifted_graphs` PASS
- [x] **T111** *(DONE)*: Upgrade Rust CLI `diff` to support directory-vs-directory `graph_ir*.json` set comparison (rejecting mixed file-vs-dir with exit `2`, preserving file-vs-file format), add `graph_ir*.json` directory expansion to `validate` & `inspect`, update stale `rust/src/bin/llm-dag-tracer.rs` top doc comment, and add pure-Rust CLI integration tests — added `discover_graph_ir_files` / `expand_graph_ir_paths` / `load_graph_ir_dir` / `write_directory_diff_report` in `rust/src/bin/llm-dag-tracer.rs` and pure-Rust zero-Python tests (`cli_diff_directories_and_error_cases`, `cli_validate_and_inspect_expand_directories`) in `rust/tests/cli_integration.rs`; verified `cargo fmt --check`, `clippy --features cli --all-targets -D warnings`, and CLI integration tests **`15/15`** PASS
- [x] **T112** *(DONE)*: Align Python CLI (`src/llm_dag_tracer/cli.py`) with `probe`, `components`, and `archs --filter` reusing `probe_repository_report`, `discover_components`, and `exporter.py` formatters, with offline unit tests in `tests/test_exporter_cli.py` — added `components`, `probe`, and `archs --filter` (`--compact` requires `--json` exit `2`) in `src/llm_dag_tracer/cli.py` and `test_cli_components_probe_and_archs_filter` in `tests/test_exporter_cli.py`; verified `ruff check` `0` errors and `test_exporter_cli.py` **`13/13`** (`6.14s`) PASS
- [x] **T113** *(DONE)*: Update `README.md` & `examples/cli_usage.sh`, bump version `0.17.0 -> 0.18.0` (`pyproject.toml`, `src/llm_dag_tracer/__init__.py`, `rust/Cargo.toml`, `uv.lock`, `.venv`, `calibration/hf_matrix.json`), refresh local gitignored `rust/Cargo.lock` `serde`, reinstall `~/.cargo/bin/llm-dag-tracer`, and pass full Python, Rust, `wasm32`, hygiene, `examples/cli_usage.sh`, and live HF `--suite smoke` gates — updated `README.md` (pure-Rust `atlas`/`diff` library APIs, directory `diff`/`validate`/`inspect`, Python CLI `probe`/`components`) & `examples/cli_usage.sh`, bumped `0.17.0 -> 0.18.0` (`uv.lock` `89` pkgs offline, local `rust/Cargo.lock` `serde 1.0.229 -> 1.0.230` untracked), reinstalled `~/.cargo/bin/llm-dag-tracer` (`0.18.0`, release `16.35s`), and verified `ruff` `0` errors, full `pytest` **`102 passed`** (`165.38s`), `cargo fmt --check`, `wasm32`, 3-feature `clippy -D warnings`, Rust **`43 passed`** (`14` pure-Rust unit + `15` CLI + `14` PyO3), hygiene audit (`61` tracked files, `0` tabs, `0` prod `unwrap`/`expect`, `0` real path leaks), `examples/cli_usage.sh` PASS, and live HF `--suite smoke` **`13/13 PASS`** (`88.5s`, zero drift)

## Completed milestone — Verify model architecture from upstream code, zero-weight graphs and checkpoint evidence

**Scope and order.** Establish configuration and parameter correctness in this repository first. Then check the graph and checkpoint evidence independently. Defer the `module-ai` comparison design until T131 passes. Work through T114–T131 in order, one tested change per task. For each fix, reproduce the failure first and keep a passing control.

### Reference sources and baseline

- **Locked environment** — tracer `0.18.0` at `5fa35a5`, PyTorch `2.15.0`, Transformers `5.26.0` from `uv.lock`. This is the reproducible offline baseline.
- **Upstream source checkout** — `$HOME/build/google-ai/transformers`, inspected 2026-12-21 at `810061e9e7a4f93ba6278e33b05e996a84d1a4e8` (`5.28.0.dev0`). Read `src/transformers/configuration_utils.py`, `models/auto/{configuration_auto,auto_factory,modeling_auto}.py` and the relevant model's `configuration_*.py`, `modeling_*.py` and `modular_*.py` under `src/transformers/`. Record the actual commit on each rerun. Keep this checkout optional and read-only.
- **Independent expectations** — use pinned public configs, explicit upstream classes on `meta`, parameter names and shapes, and original or minimal synthetic SafeTensors headers. Record model revision and input digests separately from the framework revision. Never derive expected values from the tracer output under test or from a downstream card.
- **Limits** — distinguish declared config, effective framework defaults, observed tensors and estimates. A successful export alone proves none of the disputed fields. Identify the component, task, mode and input shape for each claim. Keep unsupported or insufficient evidence visible. No weight payloads, network, private repositories or implicit remote-code execution in offline tests.

Run the two imports in separate processes from the tracer root. Check the reported import path before comparing results.

```sh
TF_SRC="$HOME/build/google-ai/transformers"
git -C "$TF_SRC" rev-parse HEAD
HF_HUB_OFFLINE=1 .venv/bin/python -B -I -c 'import transformers as t; print(t.__version__, t.__file__)'
HF_HUB_OFFLINE=1 PYTHONPATH="$TF_SRC/src" .venv/bin/python -B -c 'import transformers as t; print(t.__version__, t.__file__)'
```

**Observed on both versions.** With batch 1 and sequence length 8, the current text loader produced vocabulary logits for RoBERTa MNLI. The explicit classification model has 355,362,819 parameters versus 355,412,057 traced. Qwen3-Embedding declares a causal LM but its pooling pipeline and four checkpoint headers support a 7,567,295,488-parameter backbone. Config-only tracing counted 8,188,515,328. Qwen3-8B causal LM agreed at 8,190,735,360. Upgrading Transformers alone did not resolve these differences.

### A — Resolve the configuration and intended task

- [x] **T114** *(DONE)* **Establish independent reference cases.** In the existing offline tests, instantiate explicit upstream classes without tracer helpers or folding. Record the config source, class, output role, unique parameter count and selected tensor shapes. Start with the three cases above and an ELECTRA discriminator. Verify that substituting a same-family LM head breaks the comparison. — Five reference tests passed on 5.26.0 and 5.28.0.dev0. Substituting RobertaForMaskedLM failed with [1, 8, 50265] instead of [1, 3].
- [x] **T115** *(DONE)* **Align config entry points in `meta_loader.py`.** Compare raw JSON, dict, local file, directory and `PretrainedConfig` inputs against the upstream config class. Exercise missing and unknown `model_type`, malformed roots, `auto_map` and embedded VLA subconfigs. Preserve caller objects and report partial component discovery explicitly. — 43 offline Python checks, 10 source-checkout input checks and the PyO3 discovery test passed. Registered errors propagate and skipped inline components are named.
- [x] **T116** *(DONE)* **Check effective field values and their origin.** Test explicit values, aliases, defaults, overrides, nulls and invalid zeros. Cover GPT-2 dimension aliases, T5 `d_kv`, `dtype` / `torch_dtype`, RoPE variants, position limits, norm epsilon, activation and quantization metadata. A documented default must be distinguishable from a declared value. Reject invalid dimensions with the offending field. — Both framework versions passed 27 input tests. Rust accepted 91 historical IRs. Strict legacy readers need the updated metadata contract.
- [x] **T117** *(DONE)* **Resolve component-specific dimensions.** In `build_model_metadata` and component selection, compare text, vision, audio, encoder and decoder scopes with their actual projections. Use unequal encoder/decoder widths or head counts, nested configs, explicit head dimensions, GQA, MLA and hybrid layer schedules. Detect inconsistent layer lists and invalid expert routing counts. — 32 config tests passed on both versions, plus 47 loader, graph, audio and fixture checks. DeepSeek-V3 query width is 192 while the cache remains 512 + 64.
- [x] **T118** *(DONE)* **Select the intended model class and output.** Check `architectures` against upstream task mappings in `prepare_meta_model`. Assert class, output shape and head tensors for causal LM, masked LM, bare encoders, sequence classification and pretraining. Require RoBERTa MNLI logits `[1, 3]` and ELECTRA discriminator logits `[1, 8]` with 109,483,009 parameters. Surface ambiguous or unsupported heads. — RoBERTa MNLI and ELECTRA match their official classes, head tensors, logits and exact counts. Both BERT pretraining outputs are retained. The source checkout passed 45 focused checks.
- [x] **T119** *(DONE)* **Resolve embedding pipelines from repository evidence.** Compare `modules.json`, pooling config, checkpoint keys and the declared class. Test Qwen3-Embedding, BGE-M3 and a real causal LM control. Distinguish backbone states, pooled vectors and vocabulary logits. With only ambiguous config data, disclose the scope and avoid claiming a verified sentence encoder. — Phase A passed 155 locked Python tests, 99 source-checkout checks at 810061e9, 43 Rust CLI-feature tests and the no-default, Clippy and wasm32 gates. Original Qwen3 header totals match both scopes. BGE-M3 without headers warns.

### B — Reconcile parameter counts with the official model

- [x] **T120** *(DONE)* **Separate parameter, buffer and storage counts.** Compare full-model meta `named_parameters()` with the nine GraphIR buckets. Verify tied and untied aliases by parameter identity, never by equal shape or meta storage address. Account separately for the 58 × 256 DeepSeek-V3 routing bias buffer elements, MTP tensors and quantization scales. — The full upstream DeepSeek-V3 inventory matches all nine buckets and 671,026,404,352 parameters. 14,848 persistent router elements are counted separately. Both Qwen3 header checks, 159 locked tests, 117 source checks and the Rust gates passed.
- [x] **T121** *(DONE)* **Prove layer folding preserves the original model.** Compare folded, unfolded and independent meta inventories for dense, MoE, alternating attention, shared layers and non-contiguous schedules. Check every original layer index and multiplicity. Resolve the existing ESM 12-parameter exception in `test_calibration_offline.py` or mark the affected count incomplete. — Five independent full-depth inventories and all eight calibration fixtures agree. Folded ESM retains 140,466 parameters. Both versions passed 31 focused checks. Rust rejects duplicate indices within a stack and accepts all 91 legacy graphs.
- [x] **T122** *(DONE)* **Deduplicate shared parameters across components.** Use the parent model's ownership and aliases. Verify BART Base at 139,420,416 and T5 Small at 60,506,624 after counting shared embeddings once. Preserve component totals and never sum prefill with decode. Include an untied control. — Public BART Base and T5 Small configs match 139,420,416 and 60,506,624 unique parameters. Both modes agree and intentionally duplicated embeddings fail Rust validation. 169 locked Python tests, 128 checkout checks, 45 Rust CLI-feature tests and all other Rust gates passed.
- [x] **T123** *(DONE)* **Check multimodal component boundaries.** Reconcile missing and extra tensor names for Gemma 3 projectors, the Qwen2.5-VL LM head, Llama 4 Scout and Qwen2.5-Omni speech components. Include untraced modules in the inventory or state the exclusion. Do not label an incomplete component sum as a whole-model count. — Both versions matched all four full-depth references and rejected a wrong namespace at constant parameter count. README lists excluded modules. The locked suite passed 173 tests, the checkout passed 40 focused checks and Rust accepted 91 legacy graphs.
- [x] **T124** *(DONE)* **Define active parameter accounting.** Verify routed Top-K, shared experts, tied output heads, token embeddings and sparse PLE lookups separately. Explain the Qwen4 difference of 20,480,458,752 lookup parameters with explicit inclusion rules. Report unknown when the routing policy cannot be established. — Both versions passed six focused checks. The 20,480,458,752 PLE parameters reconcile 24,312,444,032 with 3,831,985,280 for Qwen4 text. Unknown routing stays unknown. 46 Rust tests and 91 legacy graphs passed.
- [x] **T125** *(DONE)* **Pass the standalone parser and counting gate.** Reproduce the 20 public config probes from pinned upstream inputs in this repository. Run the phase A and B cases in the locked environment and against the recorded checkout. Require exact class, shape and integer agreement for supported scopes, with expected rejections tested separately. Document every upstream difference before changing a baseline or dependency. — All 20 pinned positives and 20 wrong-head controls passed on both 5.26.0 and 5.28.0.dev0 at 810061e9. Broader runs passed 192 locked and 151 checkout tests before the 20 extra rejection cases. No baseline or dependency changes.

Run the focused tests offline. For the source comparison, set `TF_SRC` as above and verify the import path first. The source run is a local compatibility check, independent of portable CI.

```sh
HF_HUB_OFFLINE=1 .venv/bin/python -m pytest -q tests/test_meta_loader.py tests/test_tracer.py tests/test_calibration_offline.py
HF_HUB_OFFLINE=1 PYTHONPATH="$TF_SRC/src" .venv/bin/python -m pytest -q tests/test_meta_loader.py tests/test_tracer.py tests/test_calibration_offline.py
```

### C — Verify weights, graph semantics and evidence integrity

- [x] **T126** *(DONE)* **Enforce weight shape and tying evidence.** In `repo_probe.py` and Rust validation, reject a same-name K projection changed from `[1024, 4096]` to `[4096, 1024]` and a missing untied LM head. Require proof of sharing. Preserve documented packed, fused, transposed and quantized layouts with positive controls. — The five original Qwen3-8B headers passed strict validation. Transposing K or deleting the untied head returned exit 1. Both versions passed 95 checks, plus 47 Rust tests and 91 historical graphs.
- [x] **T127** *(DONE)* **Check every layer against the available headers.** Expand folded weight expectations to original indices. Deleting the Qwen3-8B K projection at layer 0 or 35 must fail a full audit. Distinguish an absent audit, an index-only key, incomplete shards and complete shape coverage. Keep config-only tracing usable and require complete evidence for a full-weight verification claim. — Original Qwen3 headers verified 399/399 and 398/398 shapes. Removing K at layer 0 or 35 failed. Both frameworks passed 113 checks, Rust passed 48 tests and 91 historical graphs. Use --require-full-weights for a complete component claim.
- [x] **T128** *(DONE)* **Verify cache geometry.** Compare traced inputs against the upstream model's cache tensors on small unfolded GQA, MLA and hybrid cases. Vary the cache length to separate per-token KV growth from fixed recurrent state. Verify layer order as well as totals. DeepSeek-V3's 61 main layers should contribute 61 × (512 + 64) = 35,136 elements per token. — Official caches at lengths 5 and 13 agreed on both versions, including fixed states and DeepSeek-V3 at 35,136 elements/token. Rust rejected a layer swap and passed 49 tests and 91 legacy graphs.
- [x] **T129** *(DONE)* **Detect semantic rewiring in Rust `diff`.** Swapping the gate and up projections around SiLU with unchanged shapes and counts must make `diff --fail-on-drift` exit 1. Compare producer roles, weight names and ports. A pure node renumbering must exit 0. A dangling edge must fail validation. — Qwen3-8B gate/up rewiring returned 1 with four wiring deltas and unchanged ops. Renumbering returned 0 and dangling input validation returned 1. All 49 Rust checks and 91 old graphs passed.
- [x] **T130** *(DONE)* **Guard graph identity and evidence scope.** In `rust/src/atlas.rs` and calibration, reject mixed models, conflicting revisions or inputs and duplicate component/mode pairs. Accept one model's distinct components and modes. Preserve source digests, versions and incomplete evidence without host paths or credentials. Test the Qwen3-8B / Qwen3-30B-A3B mix. — Mixed Qwen3 models, duplicate keys, revisions and incompatible inputs fail. Fresh Qwen3-8B modes agree. Both versions passed 153 focused tests, plus 51 Rust tests and 91 historical IRs.
- [x] **T131** *(DONE)* **Qualify the engine independently.** Run the gates below and record per-family passes, failures, unsupported inputs and skips separately. Replay pinned config cases and the negative controls above. Confirm both a failing mutation and a passing original for every new check. Document remaining unsupported scopes and review any changes to `calibration/hf_matrix.json` against independent evidence. — See [offline results](calibration/verification.md). Each Transformers build passed the same 219 tests with no skips, including 20 positive and 20 wrong-head cases. Rust passed 51 CLI-feature tests, 21 library tests without default features and 91 archived graphs. No live baseline or dependency changes.

**Checks throughout.** Keep Python and Rust contracts, CLI output, PyO3 and old GraphIR readers in scope for every relevant change. Test old inputs without optional evidence and document any incompatible schema change. Run the matching test first, then the repository CI matrix at T131, including the existing Clippy configurations. Build the Rust CLI before Python parity tests.

```sh
uv run --frozen --all-extras -- cargo build --manifest-path rust/Cargo.toml --features cli
uv run --frozen --all-extras ruff check src tests scripts
HF_HUB_OFFLINE=1 uv run --frozen --all-extras pytest -q -rs
cargo fmt --manifest-path rust/Cargo.toml --all -- --check
cargo test --manifest-path rust/Cargo.toml --no-default-features
HF_HUB_OFFLINE=1 uv run --frozen --all-extras -- cargo test --manifest-path rust/Cargo.toml --features cli
cargo check --manifest-path rust/Cargo.toml --no-default-features --target wasm32-unknown-unknown
```

### After T131 — Design the external `module-ai` comparison

Keep downstream work outside the engine's completion count. Once T131 passes, design an offline comparison in the consumer's `tools/atlas-oracle`. Start with the previously checked 12 language models and 611 logical layer positions. Compare layer counts, widths and per-layer KV increments before reconciling parameter scopes and semantic paths. Keep independent sources for official context, release history, teaching diagrams and benchmark claims. No site dependency, production Python integration or automatic verification-status changes in this milestone.

## Model Evidence v1 — Public protocol and offline consumers

**Progress** — T131 passed. **14/14 engine tasks complete** (T132–T145). Public conformance complete. The [v1 protocol](docs/model-evidence-v1.md) and native CLI passed [offline conformance](calibration/verification.md#model-evidence-v1-conformance). The six external tasks below have their own count.

**Execution order** — Complete P1–P5 in order, one tested change per task. Start each check with a failing case and an independent passing control. Use [pinned public configs](tests/fixtures/upstream), [upstream references](tests/test_upstream.py) and small synthetic headers. Keep the public tests offline and independent of private code, cards and weight payloads. Reuse the T131 checks and the [two-environment procedure](calibration/verification.md) above. Record the actual revision for the optional read-only `$HOME/build/google-ai/transformers` checkout.

### P1 — Fix the field meanings against real inputs

- [x] **T132** *(DONE)* **Pin an independent field and source matrix.** Extend the draft with a table of output pointer, GraphIR input, unit, scope, requiredness, origin and missing-value rule. Start with Qwen3-8B text decode, Qwen3-Embedding with and without pooling, and a hybrid cache. Check each expectation against config keys, explicit upstream classes or cache tensors. Identify facts unavailable from GraphIR. A missing header must leave weight evidence absent and an inferred class must stay distinguishable from a declaration. — 35 field groups and 6 upstream controls passed offline.

### P2 — Define a portable JSON contract

- [x] **T133** *(DONE)* **Check in the versioned JSON Schema and examples.** Specify one schema authority, version policy, exact integer bounds and stable component, trace, layer and evidence keys. Validate minimal, multi-component and incomplete documents offline. Reject wrong types, negative counts, missing required fields and unsupported majors. An older v1 reader must still read known fields after an optional addition. — Draft 7, 3 positive fixtures, 15 negative mutations, u64 bounds and v1 extensions passed.

### P3 — Export measurements from validated GraphIR

- [x] **T134** *(DONE)* **Export one coherent model identity.** In the pure Rust library reuse [graph grouping](rust/src/atlas.rs) and [GraphIR invariants](rust/src/schema.rs). Produce a minimal schema-valid report with provenance. Reversed input order must give the same JSON. Accept complementary modes and components. Reject duplicate pairs, mixed Qwen3-8B and 30B-A3B inputs, conflicting revisions, versions, digests and trace settings. Keep normalized config, raw file and header digests separate. — Stable identity export, graph set negatives, Clippy and wasm32 passed.
- [x] **T135** *(DONE)* **Attach field sources and safe diagnostics.** Carry aliases, defaults, effective config, overrides, fallback, inferred and derived values to resolvable pointers. Preserve conflicting observations and missing evidence. Test GPT-2 aliases, nested vision keys, real zero versus omitted legacy fields and a declaration that disagrees with a same-scope observation. Scan the serialized result for injected local paths, secrets and raw warnings. — 28 Rust tests, pointer, redaction, origin, conflict and legacy zero controls passed.
- [x] **T136** *(DONE)* **Project component architecture and task selection.** Include declared and resolved classes, output roles, widths, heads, FFN, routing, norm, activation, RoPE and position limits. Match asymmetric Whisper stacks and RoBERTa MNLI logits `[1, 3]`. Distinguish the embedding backbone from the LM head and flag untraced multimodal components. Keep unsupported fields explicit. — 9 evidence tests passed including live offline Whisper and MNLI extraction.
- [x] **T137** *(DONE)* **Restore logical layer order.** Expand folding mappings by stack and original index. Compare folded and unfolded GQA, alternating attention, shared ALBERT layers and a multi-stack case. Reject duplicate or missing indices in a claimed complete stack. Preserve unknown layer types rather than inferring them from a family label. — 11 evidence tests passed including folded GQA, ALBERT and multistack controls.
- [x] **T138** *(DONE)* **Export decode cache geometry.** Separate per-sequence KV elements and bytes per token from fixed state bytes. Compare original layer order and totals with official caches at lengths 5 and 13. Require Qwen3-8B at 73,728 elements and DeepSeek-V3 at 35,136. Detect a hybrid layer swap at constant total against the source. Prefill alone must leave decode growth unclaimed. — 13 tests passed including 73,728 GQA and 35,136 MLA elements per token at lengths 5 and 13.
- [x] **T139** *(DONE)* **Export scoped parameter inventories.** Cover unique component and parent counts, active parameters, PLE, aliases, buffers and omitted modules. Verify BART Base at 139,420,416 and T5 Small at 60,506,624. Deliberately count a shared embedding twice and reject it. Two modes must count once. Unknown routing must leave activity unknown. — 15 evidence tests passed including BART Base 139,420,416 and T5 Small 60,506,624.
- [x] **T140** *(DONE)* **Bind compute to the trace.** Preserve mode, shapes, dtype, granularity, export strategy, traced and expanded FLOPs and activation bytes. Verify two FLOPs per MAC on a small independent example. Distinguish incomplete accounting from measured zero. Keep BLOOM's equivalent counts across the two recorded implementations and retain different operator paths in GraphIR. — 17 evidence tests passed with 2 FLOPs/MAC and 1,867,776 BLOOM FLOPs.
- [x] **T141** *(DONE)* **Preserve checkpoint coverage.** Reuse `weight_coverage_status` with original-layer expected and verified counts, layout, dtype bytes and quantization auxiliaries. Exercise absent, legacy, index-only, partial and complete evidence. A transposed projection or missing first or last K weight must prevent complete coverage. Keep storage separate from model parameter counts. — 18 evidence tests passed with missing first/last K, transposed projection and shard controls.

### P4 — Validate the document and expose the interface

- [x] **T142** *(DONE)* **Validate cross-field invariants without the source graph.** Check unique keys, pointer targets, source/state consistency, layer alignment, cache sums, parameter conservation and supported coverage claims. Mutate one fact per fixture and require the offending pointer. Accept well-formed unknowns and documented conflicts. Reserve source-dependent checks such as an equal-total swap for export or independent comparison. — 21 evidence tests, targeted mutations, Clippy and wasm32 passed.
- [x] **T143** *(DONE)* **Expose native CLI export, schema and validation.** Exercise `evidence export` on files and directories, `evidence schema` against the checked-in schema, and `evidence validate` on valid and broken documents. Test stdout, `-o`, clean stderr separation, exits 0/1/2 and no partial success file after failure. Existing GraphIR `schema`, `validate`, `diff` and `inspect --atlas-summary` must keep their contracts. — Native CLI, pipe replay, 16 existing CLI tests and 91 historical single-graph exports passed.

### P5 — Demonstrate interoperability and qualify v1

- [x] **T144** *(DONE)* **Provide offline CLI, Python and Rust examples.** Use one public report to read a width with origin, ordered KV growth, parameter scope and missing weight coverage. Compare exact integers across readers, including a synthetic value above 2^53. Exercise the Rust reader without default features and Python without model loading. Document the supported commands and limitations in README. — Both readers matched the public report and the exact synthetic value 9,007,199,254,740,993.
- [x] **T145** *(DONE)* **Run the public conformance suite.** Replay the shared positive and negative fixtures, the T131 offline gates, all CI Clippy configurations, wasm32 and legacy GraphIR reads. Recheck the pinned probes in both Transformers environments. Record per-field coverage, failures, unsupported cases and skips separately. Require deterministic exports, no private inputs or leaked local identifiers and no unexplained drift before marking the contract ready for consumers. — 27 public reports, 29 components, 732 layer positions and 221 Python tests per build. Native CLI passed 76 Rust tests.

### P6–P8 — Atlas Verification v1 in the external consumer

**Progress** — **6/6 external tasks complete**. These rows belong to `rustineverything-pro/tools/atlas-oracle` and stay outside the tracer checkbox count. Offline pilot complete after T145. The adapter consumes the public document offline and compares independent `module-ai` Blueprint and card values. Keep mapping rules and report versions in the consumer. No site dependency on the tracer, automatic card edits or changes to verification flags.

| ID | State | Phase and acceptance criteria |
| --- | --- | --- |
| A1 | DONE | **P6 · Define the comparison report.** Pin report and input schema versions, card and model revisions, config identity, task, component, mode, field paths, both values, units, evidence pointers and reasons. Test all seven outcomes below and reject incorrect model pairing. |
| A2 | DONE | **P6 · Map fields independently.** Expand Blueprint segments to logical layers. Map widths, attention types, Q/KV heads, per-layer KV increments and fixed state with explicit units and scope. Keep missing inputs visible. A reordered hybrid schedule must produce a localized difference. |
| A3 | DONE | **P7 · Replay the initial cohort.** Pin the 12 language models and 611 logical layer positions with source digests. Compare counts, widths and per-layer KV first. Account for every expected position exactly once. Report gaps separately. Changing one layer must identify that model and index. |
| A4 | DONE | **P7 · Compare parameters and compute.** Align parent, backbone, head, embedding, shared weights, active experts, buffers, dtype and trace inputs. Qwen3-Embedding counts 7,567,295,488 and 8,188,515,328 must yield `scope_mismatch` across tasks. A one-parameter difference within the same scope must yield `mismatch`. |
| A5 | DONE | **P8 · Extend coverage by family.** Add MoE, multimodal, embedding and encoder-decoder controls. Include missing components and unsupported tasks. Compare semantic paths only where graph evidence exists. A summary alone cannot prove wiring. |
| A6 | DONE | **P8 · Qualify card-level reporting.** Summarize outcomes per card, field and family. Keep official context claims, release history, benchmarks and teaching diagrams tied to separate sources. Test that missing citations and skipped fields cannot raise verification coverage. Verify a read-only replay leaves content and site status unchanged. |

Only comparable fields can yield `match` or `mismatch`. Use `scope_mismatch` for incompatible definitions, `conflict` for contradictory same-scope evidence, `insufficient_evidence` for missing proof, `unsupported` for an unavailable check and `not_applicable` for a field outside the model's task. Report all seven counts. A valid evidence file alone earns no matches.

## P9–P14 — Independent verification after Model Evidence v1

**Progress** — **34/34 engine tasks complete** (T146–T179), **6/6 consumer tasks complete** (A7–A12).

### Design and acceptance

The v1 validator checks document integrity. An internally valid document can still disagree with its source. In the 15-card pilot, four independent Qwen3-8B mutations (vocabulary, position limit, activation, epsilon) escaped comparison. A prefill substitution removed 37 checks while the report still exited 0. Preserve that report mode for exploration. Require explicit evidence for a strict run.

Compare the [public fields](docs/model-evidence-v1.md) against separately read declarations, framework modules and checkpoint metadata. Keep source, component, mode, units, expected/observed values, reason and JSON pointer together. Never treat a missing value as zero or an absent alias as proof of distinct weights. Model identity, usable evidence and numerical agreement are separate questions. An archived revision can pin a config without authenticating a checkpoint. Use GraphIR for wiring. Keep card names, mappings, citation decisions and release policies in the offline consumer. Leave content, verification flags, publication and the v1 reader contract unchanged.

Work in order within each phase. Run A7 immediately after T146 to close the reproduced gap, A8 after P9, A9 after P11, A10 after P12 and A11–A12 after P13. For each item, run a failing mutation and an independent positive control before marking it done. Use the [offline gates](calibration/verification.md), tests/test_upstream.py, tests/evidence_conformance.py, native evidence tests and the consumer's locked replay. Use the locked build and the read-only checkout at `/Users/hal/build/google-ai/transformers` for framework-sensitive changes. Record actual revisions, failures, unsupported inputs and skips. Keep private fixtures and weight payloads out of public tests. Do not auto-refresh expected values from a candidate.

### P9 · P0 · Config completeness

- [x] **T146** *(DONE)* Compare vocab_size, max_position_embeddings, activation and norm_eps against raw declarations for the selected component. Mutate each in the public Qwen3-8B report and localize one failure. Missing declarations stay unknown. — Five tests passed, including all four isolated mutations.
- [x] **T147** *(DONE)* Check model_type, architectures, width and depth. Cover GPT aliases, nested text/vision and asymmetric encoder/decoder scopes. Detect conflicting aliases without borrowing sibling values. — Eight tests and 29 archived component checks, 216 matches and 16 unknowns.
- [x] **T148** *(DONE)* Compare attention heads, KV heads, head dimensions and dense FFN width. Check explicit dimensions and justified derivations separately, including MLA and GPT-2. Reject invalid dimensions. — 46 focused tests per build. DistilBERT now reads hidden_dim 3072 and activation gelu.
- [x] **T149** *(DONE)* Compare RoPE base, scaling and rotary factors where declared. Cover per-attention settings, nulls and partial dictionaries. Keep configured limits distinct from advertised context. — 15 Python and 18 pure Rust evidence tests passed, including a previously dropped interleaving flag.
- [x] **T150** *(DONE)* Verify routed experts, top-k and ordered hybrid layer types. Catch a constant-total schedule swap and distinguish missing schedules. Inventory projection bias, QK norm, sliding window, gating, norm type, shared experts, tying, output head and MTP evidence gaps. — 49 focused tests per build and 323 source matches including 10 Qwen4 indexer positions.
- [x] **T151** *(DONE)* Publish a field/source/units/unknown matrix. Replay pinned configs with a single-field mutation for every comparable field, report unsupported cases and investigate both Transformers builds. — Each build detected 323/323 isolated mutations across 29 components, with 170 undeclared fields kept unknown.

### P10 · P0 · Identity and checkpoint evidence

- [x] **T152** *(DONE)* Bind declared normalized config and raw file hashes independently. Reject changed content, duplicate keys and wrong digest origins. Exercise whitespace-only changes. — 51 tests per build including escaped duplicate keys, raw whitespace and wrong normalized digests.
- [x] **T153** *(DONE)* Bind model ID and immutable revision to an independent source lock. Distinguish captured, archived and missing revisions. Reject wrong repositories, mutable labels and conflicting revisions. — 20 tests passed, including wrong repo, mutable ref, stale pin and captured revision.
- [x] **T154** *(DONE)* Inspect local Safetensors headers and index entries without loading payloads. Bound reads, validate shard membership and offsets, and reject truncated metadata or duplicate tensors. — 102 tests and nine archived headers passed. Truncation, duplicate entries, wrong shards and invalid spans rejected.
- [x] **T155** *(DONE)* Compare names, shapes and dtype with independent expected tensors. Check real archived headers and synthetic missing, transposed and mixed precision controls. — 21 tests passed. Two archived headers matched 1,287 framework parameters, with three extra names retained separately.
- [x] **T156** *(DONE)* Reconcile storage bytes, aliases, unique parameters, buffers and quantization auxiliaries by scope. Exercise partial coverage and a wrong byte count. — 22 tests passed. A one-byte error fails and partial headers leave unique counts unknown.
- [x] **T157** *(DONE)* Replay config, framework and checkpoint evidence together. Preserve contradictions, report unavailable sources, and document reproducible offline verification without promoting unobserved weights. — 23 tests passed. All 17 pilot components bound to archived inputs, 226 matches and 63 unknowns. No promotion of absent checkpoints.

### P11 · P0 · Strict checks and coverage

- [x] **T158** *(DONE)* Expose offline verification with explicit component, required fields and trace modes. Keep default report semantics. Missing required decode must fail strict mode and an actual decode must pass. — 24 tests passed. Real Qwen3 decode succeeded, missing trace rejected by strict evaluation.
- [x] **T159** *(DONE)* Enforce requested identity and checkpoint strength, fail on conflicts or required unknowns, keep optional and task-inapplicable rows separate. Reject vacuous strict success. — 25 tests passed, including missing modes, unrelated conflicts, empty evidence and invalid requirements.
- [x] **T160** *(DONE)* Report model, distinct field and source completeness with denominators independent of layer repetitions. Test duplicate rows and missing models. — 26 tests passed. A missing model stayed in the denominator and repeated rows did not change coverage.
- [x] **T161** *(DONE)* Exercise real CLI exits 0/1/2, machine-readable reasons, invalid inputs and unchanged v1 validation. Publish strict and exploratory examples. — 27 tests and six subprocess cases passed with exits 0/1/2. Native v1 validation remained independent.

### P12 · P1 · Task and component fidelity

- [x] **T162** *(DONE)* Resolve Qwen3-Embedding from explicit pooling metadata. Test pooled backbone 7,567,295,488 versus LM 8,188,515,328 and absent pooling. — Both builds passed four pooled and unpooled controls, including both exact counts. Rust passed 18 pure and 25 CLI evidence tests.
- [x] **T163** *(DONE)* Identify DeepSeek router buffers by name and shape. Verify 58 × 256 elements separately from unrelated persistent buffers. — DeepSeek V3 and R1 each yielded 14,848 elements. An extra five persistent elements did not change the result.
- [x] **T164** *(DONE)* Reconcile Qwen2.5-VL vision, projector and text inventories against the parent. A missing projector must prevent a complete claim. — Both builds passed five multimodal checks at 73,410,777,344 parent parameters. Removed merger and missing tower controls passed.
- [x] **T165** *(DONE)* Exercise Whisper encoder, decoder, cross-attention and decode cache. Separate fixed encoder state from token growth. — 11 audio tests per build. Large v3 returned 81,920 elements per token, 245,760,000 fixed bytes and 1,543,490,560 unique parameters.
- [x] **T166** *(DONE)* Validate Mamba and hybrid conv/recurrent state with two cache lengths and a wrong layer order. — Both builds matched four cache families at lengths 5 and 13. Mamba 130M uses 2,949,120 fixed bytes. Hybrid permutation rejected.
- [x] **T167** *(DONE)* Verify encoder, classifier, embedding and reranker selection for BERT/BGE controls. Reject mismatched output roles. — 33 tests passed. Both builds reproduced BERT MLM, BGE hidden states and one-score reranker outputs.
- [x] **T168** *(DONE)* Publish per-task support and cross-version results. Record untraced components, unavailable pooling and unsupported paths explicitly. — Both Whisper cache probes and 33 verifier tests passed per build. Rust CLI passed 77 tests and all 91 historical inputs replayed.

### P13 · P1 · Graph semantics

- [x] **T169** *(DONE)* Use GraphIR producer roles and ports to verify Q/K/V sources and RoPE placement. Reject swapped sources with equal shapes. — Two-layer Qwen3 passed both builds. Equal-shape K/V swaps and bypassed Q rotation failed.
- [x] **T170** *(DONE)* Check residual branches and pre/post normalization order. Accept equivalent node renumbering. — Both builds passed renumbering and rejected a normalized skip and a bypassed FFN norm.
- [x] **T171** *(DONE)* Verify SwiGLU gate, up, activation and down paths. Reuse T129 rewiring controls. — Three tests per build, including the T129 gate/up swap and a bypassed product.
- [x] **T172** *(DONE)* Verify router, top-k, expert selection and aggregation where visible. Mark opaque operators unsupported. — Both builds passed Qwen3-MoE. Wrong port and missing weighting failed, opaque routing remained unsupported.
- [x] **T173** *(DONE)* Check decoder cross-attention and multimodal injection only across observed boundaries. A disconnected tower must stay unverified. — Six tests per build including Whisper and synthetic injection controls. Separate towers remain unsupported.
- [x] **T174** *(DONE)* Qualify semantic comparisons with independent examples and document abstraction limits. Require a demonstrated consumer need before extending the public wire format. — Nine tests per build. Llama, Qwen2 and Qwen3 dense paths passed. Missing blocks stayed unsupported. No v1 change.

### P14 · P2 · Interoperability and release preparation

- [x] **T175** *(DONE)* Run public conformance and mutation tests in offline CI after building the CLI. Test failure propagation and independent pure Rust reads. — Local CI commands passed 27 reports, 323 mutations and 19 pure Rust tests. A failing executable and malformed last input each exited 1.
- [x] **T176** *(DONE)* Compare locked and upstream Transformers periodically with recorded commits. Separate measurement drift from unexpected architecture drift. — Local 5.26.0 versus 810061e9 produced 10 measurement changes and no unexpected drift. A width mutation exited 1.
- [x] **T177** *(DONE)* Add deterministic batch verification and structured per-input failures. Test mixed valid, invalid, missing and unsupported inputs. — Both builds returned stable results for seven mixed inputs, exited 1 on mixed results, 0 on valid and 2 on empty. 33 verifier tests passed.
- [x] **T178** *(DONE)* Document Python and Rust entry points, schema compatibility, migration examples and per-family field coverage. Run examples against current and legacy fixtures. — Both readers agreed on current and legacy decode. 91 individual exports passed. Incompatible merging and absent source digests were rejected.
- [x] **T179** *(DONE)* Measure large-model wall time and peak memory on named hardware. Run release checks, record unresolved gaps and review public artifacts for private paths. No release or push. — 268 tests per build. Nine large traces reached 385.9–452.0 MiB peak RSS. Both Python packages, Rust crate and 54 reports passed the private-path scan. No publication.

### External · Offline Atlas consumer

| ID | State | Dependency and acceptance |
| --- | --- | --- |
| A7 | DONE | T146. Compare the four missed Blueprint fields. Expect 59 comparable rows and one unknown in the 15-card replay. Each isolated Qwen mutation must exit 1. — 59 matches, one unknown, four mutations and a width control each exited 1 at the expected pointer. |
| A8 | DONE | P9. Compare remaining same-scope dimensions and declarations. Keep incompatible parent/component and FFN scopes separate. — 58 more matches, eight unavailable expert widths and one parent scope difference. |
| A9 | DONE | P11. Add opt-in strict card verification and independent coverage counts. Fail on lost required decode, preserve default report output and exclude inapplicable rows. — Original 15 pass. Prefill substitution failed only Qwen3-8B, default mode stayed byte-compatible. 299 of 418 applicable field groups fully compared. |
| A10 | DONE | P12. Replay task-aware controls, compare available component inventories and preserve legitimate scope differences. — 15 strict cards passed, 1,689 comparable rows and 309 fully compared groups. Legacy controls rejected. |
| A11 | DONE | P13. Compare independent teaching paths only with actual graph evidence. Keep citations for context, release and benchmarks separate. — 19 paths matched on eight cards. A diagram mutation failed only Qwen3-8B SwiGLU. Default output unchanged. |
| A12 | DONE | A11. Triage the 29 additional archived config candidates and account for all 87 catalog entries by eligibility. Replay supported cards and prove zero content or verification-state writes. — 87 accounted for. 15 pilot, 8 additional with 40 matches, 15 diagrams, 6 unqualified and 43 without archived configs. 706 baseline checks unchanged. |

## P15–P20 — Detect lost evidence and extend Atlas verification

**Progress** — **20/20 engine tasks complete** (T180–T199), **13/13 external tasks complete** (A13–A25). P20 belongs to the consumer.

### Design and starting evidence

The public verifier already accepts required fields. The Atlas consumer currently checks only a subset in strict mode. On 2026-12-21, replacing one Qwen3-8B value with `null` and its evidence with `unknown` passed native validation. Each of `head_dim`, `intermediate_size` and `norm_eps` separately dropped fully compared groups from 309 to 308 of 421 while `--extended --strict` still exited 0. Losing `hidden_size` or supplying a wrong head dimension exited 1. Deleting a required JSON member exited 2. Preserve these distinct controls.

| Reference replay | Observed result | What to protect |
| --- | --- | --- |
| Public conformance | 27 reports, 29 components, 323 detected value mutations | Add loss-of-evidence cases alongside value changes |
| 15 cards with `--extended --strict --check-paths` | 328/440 applicable groups fully compared, 19 paths on eight cards | Compare the same inputs and enabled checks. The 112 incomplete groups remain visible |
| 1,937 rows with paths | 1,708 matches, 0 mismatches, 0 conflicts, 154 insufficient, 23 unsupported, 15 scope differences, 37 inapplicable | Counts describe observations. They cannot certify an entire card |
| 87 catalog entries | 15 strict, 8 text-only, 15 diagrams, 6 unqualified tasks, 43 without archived configs | Keep every entry in the inventory, including new and missing cards |

**Decision rule.** Compare against reviewed requirements for each model, task, component, mode, field, unit and applicable layer or path. A wrong value, contradiction or missing required observation fails the check. Flag a newly lost optional observation separately from a documented gap. A new match cannot compensate for a lost field. Keep the seven Atlas outcomes and record regressions alongside them. Reject stale or incompatible input pairs before comparing values.

**Ownership.** Keep model facts in [Model Evidence v1](docs/model-evidence-v1.md) and topology in GraphIR. Reuse `verify.py`, `semantics.py` and the native validator. Keep card rules, citations, locks and release policy in `rustineverything-pro/tools/atlas-oracle`. Use optional v1 additions only where a real comparison needs them. Require old-reader and old-document controls before accepting a schema change. No v2, site runtime dependency, automatic edits to cards or flags, or live release changes in this plan.

**Order.** Start with T180 → A13. Finish T181–T182 → A14, then P16 → A15–A18. Run A18 as a dry run. Follow P17 → A19, P18 → A20, P19 → A21–A22 and P20. Work in order within each phase. Reuse the locked environment and read-only Transformers checkout described above. Record actual versions and input digests on each run.

### P15 · P0 · Detect regressions in required evidence

- [x] **T180** *(DONE)* Exercise Qwen3-8B through native validation and `python -m llm_dag_tracer.verify --strict` with repeated `--require-field` arguments. In `tests/evidence_conformance.py`, require exit 0 on the original, 1 for each valid unknown or wrong value and 2 for malformed input. Retain the exploratory unknown case. — Native + Python 5.26.0 Transformers replay passed for Qwen3-8B (report 91dfbbd8, config f7c4eadf). Three unknowns and three wrong values returned 1, malformed inputs 2. A last-flag-only control failed. 33 verifier tests passed.
- [x] **T181** *(DONE)* Extend `check_declarations` with independent missing-evidence controls for every comparable nullable field. Report tested and ineligible mutations separately. Fail if an expected declaration vanishes from the comparison itself. Keep genuinely undeclared fields unknown. — Both builds reproduced 27 byte-identical reports per prior build (fixture set 9377127f). Detected 323 wrong values and 266 native-valid losses per build, 57 non-nullable cases excluded, 170 undeclared rows unknown. Omitted and suppressed declarations failed.
- [x] **T182** *(DONE)* Extend `tests/test_evidence_drift.py` and the existing replay to detect a lost field, component or mode even with unchanged totals. Test a simultaneous gain and loss, an approved measurement change and identical inputs. Document the distinction between validation, comparison and drift in the [offline gates](calibration/verification.md). — 39 focused tests passed. Native-valid swaps exposed both changes, partial exports isolated the BART decoder and Qwen3 decode losses. Identical inputs clean, ten allowed measurements and zero losses across 5.26.0 and source 810061e9.

### P16 · P0 · Trace source identity and checkpoint coverage

- [x] **T183** *(DONE)* Follow the same pinned config through loader, GraphIR, native export and both readers. Check repository, revision, raw bytes and normalized digest separately. A captured revision must survive. An archive-only pin or untrusted inline `_commit_hash` alone cannot establish capture. — Qwen3-8B cache revision b968826d survived with raw f7c4eadf and normalized fd4b10f2. Caller-supplied revisions ignored. Old and new readers passed. Both builds passed 274 tests each, Rust 78 CLI and 41 pure. All 15 regenerated raw hashes matched the archive.
- [x] **T184** *(DONE)* Exercise mixed component and mode exports with independently pinned headers. Reject a stale revision, swapped component and substituted digest. Preserve a config-only result when checkpoint evidence is absent. — Independent equal-count text and vision headers passed. Rejected stale pins, component swaps and a substituted inventory on either mode. Config-only remained absent. 53 focused tests per build, 27 Rust evidence tests.
- [x] **T185** *(DONE)* Extend the single-header verification path to a pinned shard set using existing index and header parsing. Require exact name, shape, dtype and shard membership. Test a missing or cross-revision shard, duplicate tensor and partial inventory without reading weight payloads. — Two header-only shards passed the CLI. Wrong shape returned 1, wrong revision 2. Missing, duplicate, reassigned or unpinned shards failed. 54 focused tests passed per build.
- [x] **T186** *(DONE)* Reconcile config, official meta modules and header inventories on one dense and one sparse or tied case. Inject an equal-count tensor swap and a buffer misclassification. Document source-by-source coverage, including missing evidence, and replay the P15 controls. — Qwen3-8B 399 and GPT-2 XL 580 independent entries matched. Renames and buffer misclassification rejected on both builds. P15 controls clean, 276 Python tests per build. Qwen3 local geometry agreed. GPT-2 headers synthetic.

### External · P0 · Atlas checks and report-only rollout

| ID | State | Dependency and acceptance |
| --- | --- | --- |
| A13 | DONE | T180. Reproduce all three silent losses through `atlas_evidence.py --extended --strict` before changing `strict_checks`. Require applicable fields by task and architecture. Each loss must exit 1 on the exact card and field. Keep all 15 originals green, including legitimate gaps, and preserve default report behavior. — All three Qwen3-8B losses now exit 1 on the exact field, previously 0. Unchanged default output. 15/15 strict, 309/421 groups or 328/440 with paths. 48 tests passed. |
| A14 | DONE | T182, A13. Pin reviewed field and path obligations separately for each run mode. Catch a missing row, repeated row, missing model and a gain masking a loss. Show a reviewable lock diff with reason and prior digest. A replay must never accept its own output as the baseline. — Locked the reviewed pre-change reference. All four modes clean (1,541/1,557/1,918/1,937 rows). Missing card, missing or duplicate row and an equal-count loss returned 1. Self-baselining returned 2. 52 offline tests and 706 reference checks passed. |
| A15 | DONE | P16, A14. Compare base and candidate captures from `module-ai`. Select changed cards and account for additions, renames and removals. Keep the base digest check intact, bind the candidate separately and flag source changes for review. Shared exporter or mapping changes trigger full replay. Verify incremental results against the full run. — Two identical 87-card exports passed 706 checks. One changed hidden size produced identical rows and failures on incremental (1) and full (15) candidate runs. Stale base returned 2, changed source withheld and flagged. 57 tests passed. |
| A16 | DONE | A15. Produce deterministic JSON and Markdown from the same comparison. Show revisions, prior and current values, units, status, pointers, lost coverage and skipped checks. Test one changed card, unchanged inputs and malformed evidence. Retain diagnostics on failure. — Repeated Qwen3-8B width mutation gave byte-identical JSON and Markdown with one changed row. Unchanged captures had no changes. Truncated evidence returned 2 and kept the slug and native error in both formats. 59 tests passed. |
| A17 | DONE | A16. Keep private CI fixture tests. Exercise incremental replay on card changes and periodic full replay on a runner with both private checkouts and the archive. Include strict paths, candidate inventory and the existing 706 reference checks. Missing inputs must report an incomplete run. Keep public CI independent of private data. Verify unchanged source, content and verification state. — Private local runner, exports at 9c2d7c7 and content c08180a0. Two identical full runs passed 15 cards, 40 candidate fields and 706 checks. Incremental change failed exactly one field. Missing probes and invalid archives returned 2. Source, content, reference and flags unchanged. 62 tests passed. |
| A18 | DONE | A17. Rehearse the publication decision offline. Expect exit 0 for matches, 1 for mismatches, conflicts or required losses and 2 for invalid input. Route first-seen gaps to review. Record each reason and demonstrate rollback to report-only behavior. Document the procedure in `model-evidence.md`. Enabling a live block is a separate decision. — 64 private tests passed. Offline pass 0, value mismatch, conflict and required loss 1, malformed 2. New unqualified card routed to review. Report-only retained verdict and reasons, changed failure exit to 0 and left invalid at 2. Full replay clean, no live policy changes. |

### P17 · P1 · Resolve measured architecture gaps

- [x] **T187** *(DONE)* Trace Qwen2.5-VL text decode alongside prefill. Check all 80 logical layers and fixed state against official cache geometry at two past lengths. Reject a one-layer change and a prefill substitution. Keep visual injection separate. — Pinned VL config 3e912dd3 on both builds. 80 × 2,048 BF16 elements per token, zero fixed state at lengths 5 and 13. Detected layer 47 with adjusted totals and a prefill-only replacement. 39 focused tests per build.
- [x] **T188** *(DONE)* Compare routed expert width, shared expert width and count against official projections in Qwen3-MoE and DeepSeek. Detect dense/expert width substitution and a wrong shared count. Preserve unknowns for opaque packing. — Both builds passed 28 native evidence and 39 verifier tests. Five archived layouts passed the legacy reader. DeepSeek V2 Lite measured 1,408 routed and 2,816 shared across two experts. Wrong widths and shared count detected, opaque packing omitted.
- [x] **T189** *(DONE)* Establish tied and distinct embedding/head parameters using official parameter identity before folding. Test tied, untied, headless and incomplete inventories. Missing aliases alone must stay inconclusive. — Both builds passed 44 focused and 29 native evidence tests. Full and folded Qwen3 tie controls agreed. GPT-2 XL tied, Qwen3-8B distinct, both headless exports and incomplete pairs unclaimed. Legacy reader accepted all four.
- [x] **T190** *(DONE)* Reconcile parent and component inventories for Qwen2.5-VL and Whisper. Account for merger, untraced heads, shared tensors and buffers exactly once. A duplicate merger or omitted head must localize the difference. — Both builds passed 49 focused tests. VL parent 73,410,777,344 plus 672 buffer bytes, Whisper 1,543,490,560 and no buffers. Localized duplicate merger, omitted or duplicated projection and one extra buffer element.
- [x] **T191** *(DONE)* Replay T187–T190 through Python and Rust readers. Check optional evidence against the v1 schema and legacy fixtures. For FLOPs, compare only matching task, mode, shapes, dtype, granularity, operator coverage and MAC convention. Deliberately change one condition. — Model Evidence 1.1.0. Rust accepted 54 prior and 54 current reports. Matched Python and Rust decode summaries. 285 Python tests per build, 80 CLI and 42 pure Rust. All 31 public traces partial per build. Complete control compared, changed conditions withheld.

### P18 · P1 · Verify more graph paths

- [x] **T192** *(DONE)* Supplement the synthetic injection tests with a small official multimodal forward on meta tensors. Trace vision → merger → text positions. Reject a severed edge and keep separate towers unverified. — Both builds traced eight patches into two merged positions and a six-token text output on meta. Wrong token, video mask, severed scatter and bypassed merger rejected. Vision alone unsupported. 11 path tests each.
- [x] **T193** *(DONE)* Check compressed MLA latent and rotary branches against the official DeepSeek path in prefill and decode. A bypassed rotary branch must fail even if output dimensions agree. — Both builds passed 15 path tests. DeepSeek V2 Lite f346286b, V3 cbf0b95d and R1 79ddea67 matched prefill and decode. Swapped split ports, bypassed normalization and unrotated keys failed.
- [x] **T194** *(DONE)* Check shared and routed MoE contributions through aggregation. Exercise a dropped shared branch, swapped routing weights and an opaque fused operator. Require explicit unsupported results when the graph hides the operation. — 18 tests per build. V2 Lite, V3, R1 and Qwen3-Next matched prefill and decode. Detected corrected scores used as weights, dropped shared output, missing gate and bypassed merge. Opaque indexing unsupported.
- [x] **T195** *(DONE)* Replay named paths in `tests/test_semantics.py` across both builds. Accept equivalent node renumbering, reject equal-shape rewiring and record limits of folded or unlabeled paths. Never infer a complete graph match from a subset. — Both builds passed all 18 path tests. All eight roles survived renumbering. Same-shape substitutions failed. Removing the second router label reproduced a false match and now yields unsupported. Rust 80 CLI and 42 pure tests passed.

### P19 · P1 · Broaden coverage using official implementations

- [x] **T196** *(DONE)* Verify BERT masked prediction, BGE pooling and RoBERTa classification with pinned task metadata and official output shapes. Reject an interchangeable-looking backbone with the wrong head or pooling mode. — Both builds passed 135 focused tests and 27 native reports. BERT masked logits [1,8,30522], BGE CLS [1,1024] and MNLI [1,3] matched. Same-suffix heads, wrong pooling and sequence length failed. Verified archived BERT Base and BGE pipeline separately.
- [x] **T197** *(DONE)* Qualify Gemma 3, Llama 4, Qwen3.5, Qwen4 and Qwen2.5-Omni by component and supported mode. Investigate rotary-frequency and audio-token warnings. Retain explicit gaps for missing towers, unsupported tasks or unverified outputs. — 16 traces across 11 components agreed with unfolded meta runs per build. 117 config matches, zero conflicts. Rejected false tower decode. Preserved Qwen3.5 legacy vision type, Scout's 64 finite frequencies and Omni's separate codec and text vocabulary scopes. No joint generation claim.
- [x] **T198** *(DONE)* Use existing Diffusers support to compare one pinned Stable Diffusion and one FLUX component inventory against official modules. Reject a swapped denoiser or missing encoder. Avoid inferring a pipeline from a lone checkpoint. — SD 1.5 at 451f4fe1 and FLUX.1-schnell at 169573f5 matched 4 and 5 components. Both builds caught exchanged denoisers and absent CLIP. A lone directory lacked a pinned index. 54 focused tests per build.
- [x] **T199** *(DONE)* Test a bounded TorchVision case with ResNet-50 and VGG-16 using official constructors without pretrained weights. Compare stage shapes and unique parameters. Reject an altered classifier. Record feasibility and dependency cost before proposing any general loader. — Both builds matched five stages and unique totals 25,557,032 and 138,357,544. Wrong classifiers lost one logit and 2,049 or 4,097 parameters. TorchVision 0.29.2 already in all extras. No new runtime dependency.

### External · P1 · Apply verified capabilities

| ID | State | Dependency and acceptance |
| --- | --- | --- |
| A19 | DONE | P17. Replay the 81 missing VL cache rows, 8 unsupported expert widths and 14 inconclusive tying rows. Show each transition and its source. Compare parent counts and FLOPs only at the same scope. Missing proof stays visible. — Both builds agreed on 1,956 rows. 81 VL cache, 8 expert widths and 12 identities newly matched. Two headless components remain inconclusive. 19 new matches including VL parent. 366/457 groups, 1,828 matches, 66 offline tests, 706 reference and 40 candidate checks passed. Seven mutations exited 1. No comparable FLOPs. |
| A20 | DONE | P18. Retain the original 19 path controls. Add only paths independently identifiable in both the teaching diagram and GraphIR. Mutate one edge per new role and require a localized failure. — 26 paths on 12 cards including all original 19. Isolated cross-layer swaps each failed one path on V3 or Qwen3-Next. Both builds agreed on 1,963 rows, 1,835 matches and 373/464 groups. 68 tests, 706 reference and 40 candidate checks passed. Separate VL injection unclaimed. |
| A21 | DONE | T196–T197. Reassess each of the eight text-only candidates against its actual task. Preserve the 40 existing comparisons. Promote only after required fields and wrong-task controls pass. List remaining blockers per card. — Both builds agreed on 667 candidate rows including all 40 original matches. BERT Base, BGE-M3 and RoBERTa MNLI now require 108 checks separately. Five retain documented projector, attention, expert or speech gaps. 70 offline tests, 706 references and paired replay passed. |
| A22 | DONE | T198–T199, A21. Account for all 87 original entries plus catalog changes. Separate the 15 diagrams, 6 unqualified tasks and 43 absent configs by available official code, configuration or paper. Identify version-specific YOLO, medical imaging and classic architecture cases. Record a reproducible failure or a passing control before proposing another backend. — 87 archived and current, zero additions, removals or changed sources. 12/15 diagrams loaded configs, 6 unqualified types rejected on both builds. Other 43 split into 5 pipelines, 13 versioned YOLO exports, 1 YAML, 22 paper links and 2 other links. 71 tests and 706 references passed. |

### P20 · P2 · External claim-level verification

| ID | State | Dependency and acceptance |
| --- | --- | --- |
| A23 | DONE | A16. Revisit the 45 context, release and benchmark rows. Pin document revision, digest and exact section or table for each claim. Test advertised context versus position limit and announcement versus revision date. A generic link earns no match. — Archive 7bfe05f6, content c08180a0. 15 configured limits and 2 release months matched, 13 announcements missing and 15 empty benchmark slots. Seven of eight additional advertised windows matched, one config-only scope. 74 tests passed including stale body and update-date controls. |
| A24 | DONE | A23. Compare benchmark value, dataset version, split, metric, units and evaluation settings. Test matched settings, a changed score, different shot counts and contradictory primary sources. Preserve missing references explicitly. — Against archive 7bfe05f6, 14 mentions of four results agree numerically. All 14 lack full evaluation conditions. 76 tests passed including changed score, split, shots, missing citation and contradictory sources. |
| A25 | DONE | A23. Inventory license, training data, token count and model lineage claims actually present. Verify each against a versioned primary source or record the gap. Test an inherited claim on a derivative model. Report citation coverage separately from architecture coverage. — Reviewed content c08180a0 across 87 details, pin 3fe52e7b. 21/26 claims on 17 cards supported, four gaps and one scope difference, no training token totals asserted. 78 tests passed, changed license exited 2, paired replay passed 706 references. |

**Completion checks.** For each task, preserve a passing control and demonstrate the relevant failure before marking it done. Use the [CI commands](.github/workflows/ci.yml) and focused tests for changed code. Run framework-sensitive cases on both builds. For external tasks use the consumer's documented offline replay and unit tests in isolated output directories. Record revisions, before/after counts, failures and unsupported inputs with the task. Review changes to evidence semantics or accepted baselines independently of the candidate output.

## P21–P24 — Verify source, component and operator boundaries

**Progress** — **6/6 engine tasks complete** (T200–T205), **5/5 external tasks complete** (A26–A30).

**Design for the current version.** Keep GraphIR v1 and Model Evidence 1.1. A local
archive proves bytes against a lock. A separately resolved repository can also
prove which revision the framework loaded. Only compare them after checking
repository, revision and both digests. Do not rewrite an archive as a Hub cache.
The last consumer replay had 15 archive pins and zero reported revisions.
Keep the 373/464 field groups, 26 named paths and 706 reference checks as
controls. No broad graph equivalence, automatic card edits or blocking rollout.

### P21 · P0 · Close gaps in the engine

Work in order with failing and passing controls. Reuse the two framework
builds and [CI commands](.github/workflows/ci.yml). Keep downstream locks
and capture paths out of the public repository.

- [x] **T200** *(DONE)* Align native identity diagnostics with the verifier. Flag mutable refs and conflicting portable sources. Require agreement with the pinned repository. Exercise a real offline Hub resolution alongside a local file and a wrong revision. — Both builds resolved Qwen3-8B b968826d with matching original bytes, retained local archive status and rejected a different revision. Fixed base revision leakage into PEFT. 63 Python tests per build, 22 native tests.
- [x] **T201** *(DONE)* Check declared numeric and boolean types before framework coercion and during independent comparison. Cover nested rotary settings, epsilon, component dimensions and aliases. Preserve valid numeric equivalence and missing declarations. — Both builds passed 191 tests. Detected boolean/number substitutions in nested RoPE arrays, invalid epsilon and tower fields. SegFormer stage counts and 1 vs 1.0 stayed valid.
- [x] **T202** *(DONE)* Reconcile token embeddings, output projection and tying against official meta parents for Qwen2.5-VL and Whisper. Detect equal-total role swaps and missing observations without counting a parent head as a traced component. — 22 focused tests per build. A conserved 1,245,708,288-parameter VL swap passed structural validation and failed the independent inventory. Whisper tied/untied controls rejected 64 misplaced parameters and inverted identities.
- [x] **T203** *(DONE)* Follow dense attention through the output projection and adjacent residual blocks. Reject same-shape bypasses and cross-layer rewiring. Preserve node-renumbering invariance and unsupported opaque paths. — Both builds passed 22 graph tests and five real dense traces each. Detected a projection using the previous layer, a Q bypass and two disconnected joins. Tied Qwen2.5 lookup survived LM-head aliasing.
- [x] **T204** *(DONE)* Separate known shape-only operators from unmeasured arithmetic in FLOPs coverage. Require explicit measurements, repeat counts and static dimensions. Test a complete matrix/view trace and incomplete variants. Measure real gaps before expanding counting conventions. — 23 native tests passed. Matrix/view complete, absent counters, unknown op and dynamic shapes partial. Across 16 multimodal traces per build, 2,766/2,781 layout nodes were identifiable. 3,568/3,566 other zero counters keep all 16 partial.
- [x] **T205** *(DONE)* Replay the 27 public reports on both builds through the native reader and independent checks. Record field mutations, identity controls, operator gaps and any framework drift. Require a nonzero exit for a deliberately broken input. — 325 Python tests per build, 44 pure and 82 CLI Rust tests. Read 54 reports and detected 323 mutations and 266 losses per build. Ten expected differences only. Wrong revision exited 2 and altered width exited 1.

### P22–P24 · External · Apply verified capabilities in order

| ID | State | Dependency and acceptance |
| --- | --- | --- |
| A26 | DONE | P22, T205. Compare independently resolved offline Hub inputs with the 15 locked files. Count revisions, byte agreement and unavailable or changed snapshots separately. Never substitute a local lock for an observed revision. — On both builds 13 separately loaded config graphs matched the pinned repository, revision and both digests. 14 byte matches, 12 complete input sets. Two cross-host sources and a missing pooling pipeline retained. Archive still reports 0 revisions. |
| A27 | DONE | P22, A26. Reconcile parent/component and router-buffer differences. Replay all reference and named path checks with one wrong scope and one bypass. Leave unmatched diagram edges and FLOPs explicit. — All 706 references, 26 paths and three component roles passed. Swapped Whisper parameters, a missing router correction and a bypassed gate failed only the affected cards. Retained 373/464 groups and explicit whole-graph gaps. |
| A28 | DONE | P22, A27. Rehearse strict eligibility separately for the three task-qualified candidates. Preserve 40 original and 108 task checks. Recheck the remaining five and prioritize one diagram with an official runnable input. — All 667 task rows and the 40 overlapping controls agreed across builds. Three prefill tasks retained 108 checks plus input validation. Five blocked. Independent reranker diagram probe matched one score and rejected two. |
| A29 | DONE | P23, A28. Review outstanding context, release, benchmark condition and lineage claims against versioned primary evidence. Separate R1 and R1-Zero. Record unavailable proof without modifying content. — 18/45 matches, including one more dated release. Rejected its same-month sibling. Seven of eight advertised contexts supported. All 14 score mentions lack comparable conditions. Separate R1 and R1-Zero citations preserve the scope gap among 26 reviewed claims. |
| A30 | DONE | P24, A29. Rehearse a repeatable paired replay with isolated artifacts and documented prerequisites. Exercise missing inputs, a changed reference and framework drift. Keep private archives out of public CI and report-only behavior unchanged. — Isolated paired replay retained 373/464 groups and passed 706 references. A changed probe alone failed one reference. Missing inputs exited 2. Width regression returned 1 or 0 with identical failure reasons. Cross-build field loss exited 1. |

## P25 — Validate text task inputs and classifier declarations

**Progress** — **4/4 engine tasks complete** (T206–T209).

**Design for the current version.** On the pinned RoBERTa MNLI input, the
strict CLI accepted a one-score reranker with three declared labels. The
classifier still passed with missing inputs, a missing mask, floating-point
token IDs, an altered token axis or no sequence length. A second experiment
showed that the framework can replace a contradictory label map or collapse
two distinct JSON keys onto one class index. Validate the original declarations
before relying on the normalized config. Check the graph inputs alongside the
head in the existing task verifier. Preserve GraphIR v1, Model Evidence 1.1
and architecture-only verification. No changes to site data or deployment.

- [x] **T206** *(DONE)* Check classifier label counts and indices against the original maps. Reject ambiguous or contradictory declarations before normalization and during verification. Keep a one-score reranker distinct from a multi-label head. Test raw JSON, mappings, local files and valid legacy configs. — All ten new tests failed on the previous behavior. Both builds passed 104 config and verifier tests, including the legacy MNLI map and an incompatible one-score reranker.
- [x] **T207** *(DONE)* Check text prefill inputs against the declared batch and sequence axes and verify output geometry. Distinguish missing evidence from contradictory evidence. Exercise locked tasks, explicit requests and no-task controls. — 202 tests passed per build. In both CLIs, the original MNLI and architecture-only controls returned 0. All six altered task reports returned 1 with the affected task alone.
- [x] **T208** *(DONE)* Replay the pinned text tasks with native validation and independent input mutations on both framework builds. Run the full offline suite and compare the 27 reports. Document task scope, failure behavior and remaining limits. — 336 tests and 18 task mutations per build. Native validation accepted 54 reports with unchanged same-build bytes. Ten expected measurement differences only.

**Follow-up from the replay.** Both builds instantiated a two-column
RoBERTa head with only `_num_labels=3` or only a one-entry `label2id`.
The verifier accepted widths of three and one respectively. Keep those
fields as consistency checks. Require a direct declaration to verify a
width and leave the framework default unverified.

- [x] **T209** *(DONE)* Distinguish direct classification widths from auxiliary label metadata. Check both tasks against the actual official meta projection with direct and auxiliary-only inputs. Retain all pinned task controls. — Both official meta heads fell back to two columns with auxiliary fields alone. Direct widths of one and three matched. Both builds passed 341 tests and retained 18 task input controls.

## P26–P27 — Check export warnings and nested text tasks

**Progress** — **6/6 engine tasks complete** (T210–T215).

**Design for the current version.** Both 325- and 341-test runs reported
the same 19 warnings in eight tests per build. Repeated exports of four
representative fixtures were stable. Keep warnings visible and check
their origins and the affected state directly. Do not change upstream
modules or the GraphIR v1 and Model Evidence 1.1 formats.

A small LLaVA configuration with a BERT text component produced classifier,
masked LM and encoder widths 3, 47 and 16. The verifier rejected all three
and accepted the parent widths 1, 87 and 77. Resolve the original component
declarations independently of the measured widths. Keep missing evidence
unknown. Preserve standalone and architecture-only behavior.

### P26 · Export warnings

- [x] **T210** *(DONE)* Check the offline pytest warning stream in CI. Recognize the reviewed test, category and attributes, including unordered lists. Demonstrate failure for an unexpected warning and permit upstream removals without suppressing diagnostics. — The ten targeted tests passed with 19 warnings visible. Both saved logs matched all 19 entries. An extra warning in a passing subprocess returned 1 and a clean run returned 0.
- [x] **T211** *(DONE)* Exercise recurrent state isolation and the actual weight and buffer inputs of EnCodec, Mimi and Oobleck. Check repeated exports and demonstrate that a missing or substituted source fails the relevant control. — Both builds passed ten tests with 19 warnings visible. Removing one input from the LSTM, a codebook and a normalized convolution or retaining one recurrent state passed the old checks and failed the new ones.

### P27 · Text component scope

- [x] **T212** *(DONE)* Align raw component lookup with the loader for direct and wrapped text towers, including language and LLM config names. Check nested declarations before normalization. Test competing parent, sibling and child declarations and source pointers. — Nine tests exposed the original selection and provenance gaps. Both builds passed 119 focused tests. The source build retained language_config and llm_config paths for Unlimited OCR and Nemotron H Omni. Unknown primary backbones cannot fall through to a second alias.
- [x] **T213** *(DONE)* Verify all five text tasks against the selected component. Test official meta outputs, wrong parent widths, missing declarations and non-text components. Exercise explicit, locked and architecture-only comparisons. — Both builds passed 121 config and verifier tests. All five official BERT controls and five parent substitutions were structurally valid. Both task modes rejected all substitutions and a pooled substitution also failed the hidden width comparison.
- [x] **T214** *(DONE)* Replay the full offline suite and 27 public reports per build. Compare warning origins, mutations and framework drift. Document the CI command, upgrade review and task boundaries. — Both builds passed 354 tests. All 19 warnings matched the prior eight origins. All 54 reports retained identical same-build bytes, with 323 changes, 266 losses and 18 task mutations detected per build. Ten expected measurement differences only.

**Follow-up from the public replay.** The BART encoder failed the generic
class suffix check. Substituting its parent or the T5 encoder passed.
Use the exact classes established by the existing full-parent controls
for these two text encoders. Leave other head families unchanged.

- [x] **T215** *(DONE)* Check BART and T5 text encoder classes against their official components. Reject parent and cross-family substitutions in both task modes. Replay both public encoder reports and retain the multimodal text controls. — Both builds passed 356 tests and the same 19 warning checks. Four public encoders passed. Each CLI accepted ten controls and rejected 12 class substitutions, including wrong locks. All 54 reports retained their original bytes.

## P28 — Account for explicit elementwise addition and multiplication

**Progress** — **3/3 engine tasks complete** (T216–T218).

**Design for the current version.** In 31 public traces on Transformers
5.26.0, 995 explicit zero counters belong to `aten.add.Tensor` and
`aten.mul.Tensor`. Replaying their operands on PyTorch meta tensors
reproduced 877 floating outputs and 118 integral outputs. Seven floating
products include an integer tensor. Counting by name or by the first
input alone can misclassify work.

Keep the calibrated two-FLOPs-per-MAC counters, GraphIR v1 and Model
Evidence 1.1 unchanged. Report these two operations separately in the
verifier. Require static operands, recorded scalar literals, unit addition
scale, matching output geometry and dtype, and an explicit positive repeat.
Count one floating operation per broadcast output element. For example,
adding [2, 1] to [1, 3] contributes six operations, or 24 for four repeats.
An integer mask product with integral output contributes none. Preserve
unknowns and never promote a partial graph based on a subtotal.

- [x] **T216** *(DONE)* Replay addition and multiplication on meta tensors in the Python verifier. Test broadcasting, scalar literals, promotion, folding, missing evidence, conflicting observations and existing counters. Check a real export against independent arithmetic and the original PyTorch counter. — Both builds passed eight targeted tests. The small export retained 24 MAC-based FLOPs and accounted separately for 20 elementwise FLOPs. All 24 incomplete or conflicting cases stayed unknown. The 5.26.0 replay classified 877 floating and 118 integral nodes.
- [x] **T217** *(DONE)* Make the result available with Python extraction as an optional separate JSON file. Keep each component and mode distinct. Check default output stability, saved GraphIR replay and folded versus unfolded results. — Both builds preserved the default GraphIR and Model Explorer bytes for Qwen2 prefill and decode. Saved GraphIR reproduced the two reports. Folded Whisper encoder and decoder subtotals matched separate unfolded exports.
- [x] **T218** *(DONE)* Check both builds against the 31 public traces, including non-floating operations and subtotals. Replay the full offline suite, validate all reports natively and compare their bytes. Document usage, remaining gaps and the operator counting convention. — Each build passed 359 tests with 19 reviewed warnings and classified all 995 additions and products. SDPA accounted for three fewer visible floating additions on the source build. All 54 native reports kept their prior bytes. All 31 traces per build retained partial compute coverage.

## P29 — Check reductions, normalization and activation work

**Progress** — **5/5 engine tasks complete** (T219–T223).

**Design for the current version.** Both sets of 31 traces contain 138
sums, 71 means, nine cumulative sums and 56 LayerNorm calls with zero
counters. Two sums reduce a single element. The source build has nine
explicit softmax calls compared with twelve on the locked build. Count
only visible nodes. Do not infer hidden arithmetic from model names.

Extend the meta replay in the Python verifier. Keep the add/multiply
report stable. Offer a wider optional report including those same nodes.
Separate scalar arithmetic from comparisons and special function calls.
For two groups of three, sum costs four additions and mean costs another
two divisions. Full affine LayerNorm with reusable centered values costs
44 scalar operations and two reciprocal square roots. Weight-only and
bias-only exports have indistinguishable argument slots, so leave a
single affine input unknown. Reject ambiguous axes, types and shapes.
Preserve GraphIR, Model Evidence, the calibrated MAC totals and partial
coverage. These formula counts do not predict hardware instructions.

- [x] **T219** *(DONE)* Check sums, means and cumulative sums on meta. Test axes, keepdim, explicit dtypes, integral output, empty groups, repeats, contradictory evidence and add/multiply compatibility. — Seven targeted tests passed per build. All 218 reductions were classified per build, including seven integral scans. All 62 existing add/multiply reports retained their original bytes.
- [x] **T220** *(DONE)* Check LayerNorm, L2 norms, squares, cubes, reciprocal square roots, softmax and explicit activations. Separate arithmetic, comparisons and special functions. Check real exports and invalid observations. — Both builds passed 82 tests. The replay checked 298 and 295 additional nodes respectively. Eager execution rejected an integral LayerNorm bias accepted by meta, now independently guarded.
- [x] **T221** *(DONE)* Expose the wider report through the Python CLI. Check default files, independent saved-graph replay and folded versus full-depth totals for both modes and multiple components. — Qwen2 and Whisper passed both builds, including saved graph replay and compact output. Full-depth Qwen3-8B confirmed 36,419,912 prefill and 4,552,489 decode scalar FLOPs in scope, with separate matching special function counts.
- [x] **T222** *(DONE)* Cross-check the public traces against independent formulas on both builds, test a bad observation, replay all offline tests and compare native reports. Publish conventions, examples and limits. — Each build passed 365 tests with the same 19 reviewed warnings. All 1,511 and 1,508 in-scope nodes agreed with independent counts. Four altered outputs failed. All 54 reports passed native validation with unchanged bytes.

**Follow-up from eager checks.** The installed PyTorch meta kernel
exported an explicitly Boolean cumulative sum. CPU execution rejected
the same call. A Boolean mask with the default integer promotion worked.
Retain that distinction when replaying saved observations.

- [x] **T223** *(DONE)* Leave explicit Boolean cumulative sums unknown. Test matching but unsupported output types, default integral promotion and mixed-precision LayerNorm. Recheck both public cohorts. — Both builds passed 367 tests with the original 19 warnings. The Boolean scan failed the old guard and now stays unknown. Both reduced-precision controls passed. All 54 reports and both conformance summaries retained identical bytes.

## P30–P36 — Audit fused attention and extend independent checks

**Progress** — **5/5 engine tasks complete** (T224–T228), **4/4 external tasks complete** (A31–A34).

### Design for the current version

The locked and source exports have 27 and 30 visible ATen scaled dot
product attention (SDPA) calls across 31 traces each. The existing counter
already includes both matrix products. The Python arithmetic report only
checks explicit operators. Keep both reports, GraphIR and Model Evidence
unchanged. Audit SDPA separately using four-dimensional Q/K/V, recorded
attributes, broadcastable masks, meta replay and the two dense products.
For two query heads, three queries, five keys and widths four and six,
expect 600 matrix FLOPs, 30 scores and six softmax groups. A dense
reference formula can estimate scaling, additive masks and stable softmax.
It cannot determine skipped positions, kernel instructions or latency.
Separate inconsistent observations from missing or unsupported evidence.
No subtotal upgrades partial coverage.

Use the P29 type report as a reproducible failure control. Keep optional
framework imports lazy. Follow with a paired, report-only Atlas replay
against the A30 baseline. Keep card mappings, private sources and
eligibility outside the public engine. Missing independent evidence must
remain visible. Do not edit cards, publish, or change site verification flags.

### P30 · P0 · Fused attention

- [x] **T224** *(DONE)* Audit SDPA counters and dense reference work in Python. Test real exports, grouped queries, different value widths, masks, causal attention, repeats, missing inputs, incompatible geometry and altered counters against eager PyTorch. — Both builds passed 86 tests. Four CPU and meta cases agreed. The checker rejected eight contradictory observations and excluded 15 unsupported or incomplete ones.
- [x] **T225** *(DONE)* Export the audit through an opt-in Python CLI file. Check saved GraphIR replay, prefill and decode, folded versus full depth, unchanged default files and previous diagnostics. Document units and exclusions. — Both builds matched the four-layer Qwen2 exports for prefill and decode, including default file bytes, saved graphs and expanded counts.
- [x] **T226** *(DONE)* Cross-check every public SDPA observation on both framework builds with independent product counts. Reject corrupted observations, compare the native documents with P29 and record coverage. — All 27 and 30 SDPA nodes matched. Three corrupted inputs failed per build. All 54 native reports retained their P29 bytes with ten expected cross-build differences.

### P31 · P0 · Static checking

- [x] **T227** *(DONE)* Clear the 29 verifier, eight conformance and three audio test Pyright errors without suppressions. Recheck the touched files, both offline suites, warning origins, native conformance and cross-build drift. — Pyright 1.1.414 reported zero errors on all seven files in both environments. Each passed 369 tests with the original 19 warnings. Both conformance summaries and all 54 reports stayed byte-identical.

### P32–P35 · External · Offline Atlas checks after P31

| ID | State | Dependency and acceptance |
| --- | --- | --- |
| A31 | DONE | P32. Replay the five blocked task candidates and add a repeatable independent single-score reranker check. Test wrong width and invalid inputs. Keep the 108 qualified checks separate. — Both builds matched the single logit and retained the original 108 task and 40 field checks. All five blockers remain. The private tool suite passed 83 tests. |
| A32 | DONE | P33, A31. Break down the 91 incomplete groups by missing evidence or scope. Check one additional diagram path against a real export and a bypass. Recheck the 706 references without assuming entire-graph equivalence. — Paired replay passed 706 checks. The gaps split into 61 insufficient, 15 scope-limited and 15 unsupported groups. Both builds rejected five path edits each. |
| A33 | DONE | P34, A32. Distinguish missing and scope-limited context, release and lineage sources in the offline review. Exercise one wrong model or revision and preserve explicit gaps. — The index identified 12 missing release announcements and two unproven lineage claims. A context default and a training claim remained scope-limited. An altered revision failed and all historical rows were unchanged. |
| A34 | DONE | P35, A33. Report missing comparison conditions across the 14 benchmark mentions. Exercise complete, incomplete and conflicting controls. Keep numeric agreement distinct from comparability. — All 14 mentions agreed numerically. No same-condition comparison was possible. All 22 citation occurrences lacked a recorded split. Complete, missing and conflicting controls passed. |

### P36 · P2 · Public interoperability

- [x] **T228** *(DONE)* Exercise the public reader with supported and incompatible versions, absent decode evidence and partial compute coverage. Document the third-party workflow and run an offline release rehearsal without publishing. — Both release readers agreed on 1.0 and 1.1 decode profiles, including partial coverage, and rejected unsupported versions and a valid prefill-only query. Each build passed 379 tests with 19 reviewed warnings. All 54 public reports passed native validation.

## P37 — Verify dimensions in the correct config scope

**Progress** — **4/4 engine tasks complete** (T229–T232).

### Design for the current version

The locked and source Transformers builds both accepted a zero decoder
depth for BART, Whisper and T5. Metadata then reported an encoder depth
for that decoder. BLOOM with hidden_size 64 and n_embed 96 built a width
of 96 attributed to the 64 declaration. In a Qwen2-Audio probe the
verifier missed four declared encoder fields. A width of 64 and four
attention heads should independently give 16 channels per head.

Check raw values before framework normalization and effective dimensions
before folding. Limit equivalence to aliases consumed by the selected
config class. Preserve nullable defaults, distinct encoder and decoder
settings, valid per-stage arrays and the existing dtype precedence.
Use raw config paths for independent comparisons. Keep the two public
schemas, the existing 27-report baseline and external cards unchanged.

- [x] **T229** *(DONE)* Reject invalid encoder and decoder dimensions before folding. Test raw inputs, nested audio, preconstructed configs, asymmetric stacks and nullable T5 defaults. — Both builds passed the 65 config tests and the 103-test loader, audio, config and diffusion run. All 13 failing controls now reject invalid values with field paths. Nullable and asymmetric controls pass.
- [x] **T230** *(DONE)* Reject conflicting dimension aliases in one config scope. Exercise GPT-2, BLOOM, nested towers, equal values, unrelated fields and independent conflict diagnostics. — Nine failing cases now pass. Each build passed 147 focused tests and loaded all 27 pinned configs. The independent comparison matched four equal controls and reported all four contradictory controls as conflicts.
- [x] **T231** *(DONE)* Verify audio tower declarations and isolate stack-specific decoder expectations. Test missing declarations, conflicting scopes, a changed observation and exact source paths. — Five failures reproduced first. All 155 config and verification tests passed on each build. The locked Omni audio export matched nine fields and failed a strict request for undeclared KV heads.
- [x] **T232** *(DONE)* Replay a pinned Omni audio export through the native reader and independent checks. Test field mutations and losses. Compare both full suites, warning origins, existing native reports and cross-build drift. Document the boundaries. — Each build passed 408 tests with the original 19 warnings. Omni audio added nine matched mutations and seven detected losses. Both official meta parents confirmed all 32 layers and 639,647,232 audio parameters. All 54 original reports retained identical bytes per build, with ten expected cross-build differences. Pyright still reports the same 176 pre-existing errors across the five checked files.

## P38 — Align raw declarations and effective model dimensions

**Progress** — **2/2 engine tasks complete** (T233–T234).

### Design for the current version

DistilBERT accepted hidden_dim 0 and built an empty 0 × 768 FFN projection.
The verifier rejected the same input. A BERT width of 64 with an unrelated
n_embd of 96 produced a false conflict despite a 64-channel meta model.
Validate DistilBERT's scalar before construction and before folding. Preserve
the source of its actual FFN width. Select dimension keys from the raw
component and the official class metadata, without loading defaults or
trusting an output pointer. Use the same width declarations for task
checks. Keep explicit legacy names, untyped inputs and stack rules covered.

- [x] **T233** *(DONE)* Validate DistilBERT hidden_dim in raw, nested and effective configs. Check the projection, provenance, invalid scalar types and unrelated fields. — All ten failing controls now pass. Both builds passed 165 focused tests with unchanged Pyright counts. The meta projection confirmed a declared width of 128 and the default of 3072.
- [x] **T234** *(DONE)* Scope independent dimension comparisons and text task widths to the applicable aliases. Check true conflicts, missing fields, derived values and nested paths. Replay native exports and document the boundary. — Both builds passed 209 focused tests. A native BERT export confirmed 64 channels with n_embd 96. Invalid DistilBERT and conflicting GPT-2 inputs failed. All 27 reports per build retained 323 matches, 323 mutation detections and 266 loss detections.

## P39 — Make the configuration and verification paths type-clean

**Progress** — **4/4 engine tasks complete** (T235–T238).

### Design for the current version

Both environments report the same 176 Pyright errors across five files.
The loader has 129, config tests have 39 and verifier tests have eight.
Use real module paths, narrow optional values and check cache capabilities
where each state is bound or read. Preserve model selection, registered
module names, parameter identities and cache tensor order. Keep both
public schemas unchanged. Use the original five-file Pyright invocation
in both environments without ignoring errors or weakening its rules.

- [x] **T235** *(DONE)* Resolve test diagnostics with typed inputs, concrete module and parameter lookups, and explicit presence checks. Keep invalid input and shape tests effective. — Pyright reproduced 47 errors in the two test files and now reports zero there in both environments. Both passed 180 focused tests. The 129 loader diagnostics remain.
- [x] **T236** *(DONE)* Narrow decode cache layers and state shapes. Exercise hybrid, sliding, recurrent, legacy and Whisper cache paths, including incompatible states. — Five failures reproduced, including a silently truncated Whisper cache. Both builds passed the 40-test decode selection and the 35-test rerun with malformed legacy output. Loader diagnostics fell from 129 to 39.
- [x] **T237** *(DONE)* Resolve remaining loader diagnostics at framework mappings, model selection and wrapper boundaries. Test missing or incompatible capabilities and actual task outputs. — All five files passed Pyright in both environments. Each passed 305 focused tests and a 19-test codec and encoder rerun. mT5 and LongT5 now use their official encoder classes. Folded and full traces agreed with the corresponding meta encoder counts.
- [x] **T238** *(DONE)* Document a reproducible type gate. Run both full offline suites, compare reviewed warning origins, replay native conformance and check per-build report bytes and cross-build drift against P37. — Both environments passed the documented five-file type check and 447 tests with the same 19 reviewed warnings. The pure reader accepted all 54 byte-identical reports. The ten expected cross-build differences remained with zero unexpected changes. The separate Omni evidence was unchanged.

## P40 — Regress real T5 variants against official meta models

**Progress** — **3/3 engine tasks complete** (T239–T241).

### Design for the current version

The official mT5 Small and LongT5 Local Base models expose shared
embeddings and totals of 172,119,424 and 222,903,552 parameters on meta.
The tracer returned both stack counts but no parent inventory. The raw
verifier missed gated-gelu and LongT5 n_positions. Six heads of width 64
in mT5 project to 384 channels from 512. The explicit d_kv matters.
UMT5 Small omits model_type. Reject ambiguous raw input and test the
explicit official config separately, without inventing a declaration.

Use exact archived configs and the existing identity-based inventory.
Check both encoder and decoder classes. Retain original declarations
when comparing normalized activation and tying with the actual module.
Keep extra cases outside the 27-report baseline and preserve both schemas.

- [x] **T239** *(DONE)* Pin three public configs and compare folded and full traces with full-depth meta parents. Check shared parameter identities, output roles, backbone selection and incompatible decoder classes. — Six failing cases now pass. Both builds passed 24 focused tests and the five-file type gate. Full and folded traces matched all three meta parents, including 175,333,376 parameters for the explicit UMT5 config.
- [x] **T240** *(DONE)* Check T5-family projection dimensions, activation, legacy positions and embedding identity against scoped declarations. Exercise absent, contradictory and unrelated keys. — All 14 failing controls now pass. Both environments passed 294 focused tests and the five-file type check. Real projections confirmed d_ff and d_kv. Tying checks retain the raw false value and require measured sharing.
- [x] **T241** *(DONE)* Replay extra native exports in both environments. Detect field mutations, observation losses and wrong encoders. Keep raw and effective config identities distinct. Document the new coverage. — Both builds passed 46 probes and controls. The native reader validated six extra exports. The two archived reports per build matched 42 fields, caught 42 mutations, 34 losses and two wrong encoders. Only the version and corresponding effective digest differed for UMT5.

## P41 — Measure additional arithmetic on exported graphs

**Progress** — **3/3 engine tasks complete** (T242–T244).

### Design for the current version

The 31 saved graphs in each build contained six floating subtractions
and 21 divisions. Together these represent 12,031,936 expanded scalar
operations. The same graphs contain explicit sine, cosine, log and sqrt.
Extend the optional operator report using validated PyTorch meta replay.
A broadcast to [2, 3] contributes six scalar operations for subtraction
or division. A sine on the same shape contributes six calls only. Keep
sign changes, in-place operations and value-dependent softplus outside
the count. Preserve the add/multiply report, SDPA analysis, two FLOPs
per MAC and partial coverage in Model Evidence 1.1.

- [x] **T242** *(DONE)* Count explicit subtraction and true division. Check scalar and tensor promotion, broadcasts, integer and Boolean operands, invalid attributes and the narrower report. — Both builds passed 144 focused tests and seven-file Pyright. Each saved cohort added 11,857,920 expanded subtractions and 174,016 divisions. The 17 and 18 integral subtractions contributed zero. Mixed Boolean subtraction failed the eager control.
- [x] **T243** *(DONE)* Count explicit sine, cosine, log and square root calls separately. Check dtype promotion, malformed observations, empty tensors, repeats and duplicate counters. — Each environment passed 146 focused tests and seven-file Pyright. The 31 saved graphs added 9,600 sin, 9,600 cos, 128 log and 32 explicit sqrt calls in each build without increasing scalar FLOPs.
- [x] **T244** *(DONE)* Independently replay all new operations against both builds. Compare the unchanged report bytes, drift, warning origins and test results. Publish counting rules and measured limits in the repository. — Both builds passed 471 tests with the same 19 warnings and 12 combined malformed-output controls. Rust validated 60 reports. All 54 original reports were byte-identical to P39. The same ten expected cross-build differences remained. All 31 traces per build retain partial coverage.

## P42 — Use scoped citations in strict Atlas replay

**Progress** — **2/2 external tasks complete** (A35–A36).

### Design for the current version

The paired replay compares 373 of 464 applicable groups. The separate
citation audit already verifies 15 configured position limits and three
release months. Read those pinned sources again for each candidate.
Keep the card as expected, the source as observed and retain the exact
revision, digest and JSON pointer or line range. A decoder limit of 448
cannot establish an advertised window. A dated announcement must identify
the right model. A changed card value must fail, even if the baseline
matched. Require the 18 gains without dropping any previous check.

Keep remaining gaps actionable by listing each group once per card with
its scope and reasons. In particular a parent embedding pair cannot
prove that a head ran in the text tower. Preserve the benchmark gaps,
partial compute and whole-graph exclusions. Only the offline consumer
changes. No card, site flag, schema or deployment changes.

| ID | State | Dependency and acceptance |
| --- | --- | --- |
| A35 | DONE | Share source selection with the citation audit. Verify 15 position limits and three release months against authenticated inputs. Lock only the reviewed gains. Exercise missing claims, wrong sources, different values and all four replay modes. — All four modes passed with 18 reviewed gains on 15 cards and 15 gains on 12 cards. The prior architecture rows and the separate audit were unchanged. All 88 consumer tests passed. |
| A36 | DONE | A35. Account for all 91 original gaps by card, field and reason. Replay both framework builds and the 706 references. Require localized failures for changed and missing metadata and keep the dedicated citation report stable. — Both builds compared 391/464 groups and agreed on all 1,963 statuses. All 706 references passed. Four altered or removed claims failed locally. The 43 missing, 15 scope-limited and 15 unsupported groups remain explicit. All 89 tests passed. |

## P43 — Type-check upstream reference tests

**Progress** — **2/2 engine tasks complete** (T245–T246).

### Design for the current version

Both Transformers environments report 110 Pyright errors in
`tests/test_upstream.py`. Use the existing failing diagnostics and real
meta models as controls. Check optional results before consuming them.
Use the official configuration and named PyTorch accessors to verify
module roles, parameters and shapes. Keep the assertions independent
of tracer internals. No type suppressions or looser comparisons.

- [x] **T245** *(DONE)* Require optional inventories, config classes, cache summaries and checkpoint evidence at the point of use. Check the affected tests and remaining diagnostics in both environments. — Both builds passed 42 targeted tests. Pyright dropped from 110 to 51 errors, with no optional member or optional call errors left.
- [x] **T246** *(DONE)* Resolve dynamic module and configuration access. Verify zero Pyright errors on all eight files, full offline tests, warning origins and unchanged native evidence in both environments. — Both builds passed Pyright on eight files and all 471 tests with the same 19 warnings from eight tests. Six config pairs agreed and five temporary mutations failed per build. All 60 native reports retained their original bytes and the ten expected cross-build differences remained.

## P44 — Check dated releases, training data and model lineage

**Progress** — **2/2 external tasks complete** (A37–A38).

### Design for the current version

Of 464 applicable groups, 391 have comparisons. Twelve release months
lack citations in the archive. Pin the publishers' dated announcements
and the exact variants they cover. Keep reviewed extracts separate from
the SQLite snapshot and allow replay against saved originals. A later
checkpoint, paper submission or page update cannot establish release.
Only reviewed date gains may change strict coverage.

Two BGE tokenizer files have different bytes. Their ordered vocabularies
agree, while normalization differs. Check the vocabulary and each
configured limit independently. Use content digests for unversioned
documents. Preserve distinctions between images and patients, training
and architecture, and parent and derivative. Keep all new logic in the
offline consumer. Leave the tracer, schemas, cards and site unchanged.

| ID | State | Dependency and acceptance |
| --- | --- | --- |
| A37 | DONE | Bind official release extracts to exact repositories and document digests. Verify all four modes and reject altered dates, sources and variants. — All 15 months agreed. Verified 10 originals and all four modes. The only changes were 12 release gains in the extended set and nine in the pilot. Coverage reached 403/464 and 91 tests passed. |
| A38 | DONE | A37. Check the two BGE vocabularies and limits, GPT-2 corpus and Swin pretraining evidence. Report only what the sources establish and test altered evidence. — Verified 13 originals. Both BGE vocabularies had 250,002 entries and limits of 8,192. GPT-2 matched the archived paper. Swin images remain distinct from cases. Direct provenance support rose to 23/26. |

## P45 — Compare benchmark conditions independently of numbers

**Progress** — **2/2 external tasks complete** (A39–A40).

### Design for the current version

The current audit finds 14 matching numbers across 22 citations, with no
documented split. The archived embedding paper includes a second table
for code retrieval. Check its model, average, metric, version and task
count against the summary. Keep the missing card conditions visible.
A general error reduction cannot establish WER. Expose contradictions
even when another field is absent. Treat untyped or malformed scores,
partial numeric matches and ambiguous labels as invalid evidence.

| ID | State | Dependency and acceptance |
| --- | --- | --- |
| A39 | DONE | A38. Verify score labels, headers and settings against the archived tables and bilingual mentions. Require agreement with the detailed code results. Never copy a source condition into the card. — All 14 numbers agreed. Two appendix tables confirmed the English and Code means. Code v1 and nDCG@10 were verified on the paper side. All eight altered table controls failed and 99 tests passed. |
| A40 | DONE | A39. Report per-reference differences, validate score types and ranges, and test comparable, conflicting, incomplete and unrelated evidence. Replay both framework builds and verify localized failures. — Both builds agreed on 1,963 statuses and passed 706 checks each. Four metadata regressions failed locally. All 101 tests passed. The 14 mentions lack splits and the English Whisper metric differs in scope. No score was promoted. |

## P46 — Keep public Model Evidence consumers compatible across v1

**Progress** — **4/4 engine tasks complete** (T247–T250).

### Design for the current version

In the Qwen3-8B example an extra subtotal of 100 makes native validation
fail. Subtracting 100 from an existing bucket can then hide a real deficit.
Count only the nine required v1 buckets. Keep exact integer and conservation
checks for those buckets. A new optional measurement cannot redefine a total.

Moving the width evidence up one level is valid but turns a match into
unknown in Python. Omitting the optional architecture block raises a key
error. Use the closest covering observation only for a present value.
Retain field-specific gaps, conflicts and strict requirements. A valid
report can lack the measurements required for a particular query.

The two decode examples disagree on missing parameters and neither
reports the revision warning or the MAC convention. Keep their existing
keys. Show what the report actually records alongside the selected
measurement. Compare both programs on identical validated inputs from
the checked-in 1.0 sample and fresh 1.1 exports. Exercise synthetic minor
extensions and reject malformed inputs at the native validation boundary.
Keep GraphIR, the 1.1.0 exporter, the wire schema and site policy unchanged.

- [x] **T247** *(DONE)* Restrict native parameter conservation to the v1 buckets. Accept additive subtotals, reject compensated deficits and retain exact counts. — Both native regression tests failed before the fix. All 24 pure Rust tests passed. The CLI accepted the extra subtotal and rejected the 100-parameter deficit at the breakdown pointer.
- [x] **T248** *(DONE)* Resolve inherited configuration evidence and handle omitted measurements. Test the nearest source, explicit states and strict versus exploratory verification. — Both builds passed 115 verification tests, batch replay and Pyright. A covered width now matches. Omitting architecture fails the two default strict fields only. Empty projected RoPE groups cannot establish a match.
- [x] **T249** *(DONE)* Align the standalone Python and Rust decode examples on optional inventories, required width, source identity, diagnostics and FLOP conventions. Preserve large counters. — All 11 standalone Python and two Rust tests passed. Both readers produced identical profiles for seven inputs including Qwen3 and Qwen2.5-VL exports from both builds. Missing inventory stays null and missing width fails.
- [x] **T250** *(DONE)* Exercise the examples and native validator together in CI. Document and replay a third-party workflow across both framework builds, old reports, minor extensions and invalid inputs. — All 15 cases agreed per build. Three deliberately faulty readers failed. The external Rust crate and isolated Python walkthrough passed. Each build passed 479 tests with 19 reviewed warnings. All 60 reports retained their previous bytes with no unexpected cross-build drift.

## P47 — Verify fixed-length speech inputs against official encoders

**Progress** — **3/3 engine tasks complete** (T251–T253).

### Design for the current version

Whisper large-v3 and Qwen2-Audio-7B-Instruct both accept a zero Mel
dimension and prepare [1, 80, 911] from an incompatible preprocessor.
Their official first convolutions require 128 channels and the two
strides require 3,000 frames. Both encoders have 636,968,960 parameters,
but Qwen2-Audio pools the sequence a second time. Pin the two public
configs and check the actual meta modules in the locked environment
and /Users/hal/build/google-ai/transformers. Use the existing v1 input
tensors as independent observations. Keep packed Omni and waveform
inputs separate. No weights, remote code, new schema or new dependency.

- [x] **T251** *(DONE)* Pin the configs and check raw, nested and effective Mel dimensions. Reject incompatible fixed-length preprocessing before export. Compare both folded and full encoders with the official modules. — Both builds passed 44 focused tests and Pyright. The 19 initial failures are covered. Both encoders matched the full meta counts and returned 1,500 and 750 steps respectively.
- [x] **T252** *(DONE)* T251. Verify input channels and frames per trace against scoped declarations. Test altered, absent, ambiguous and unsupported observations, with strict and exploratory checks. — Six failing tests now pass. Both builds passed 241 config and verification tests and Pyright. Undeclared or dynamic axes cannot pass strict requirements.
- [x] **T253** *(DONE)* T252. Replay both archived inputs through native export and validation on both builds. Exercise mutations and losses and record the reproducible results separately from the existing cohort. — Two native reports agreed across builds. Four changed axes and four missing axes were detected per build. All six T5 variant files remained byte-identical to P46.

## P48 — Reconcile component and parent measurements

**Progress** — **2/2 engine tasks complete** (T254–T255).

### Design for the current version

The two Qwen2-Audio traces count the audio tower and a language model
including its head. Their sum omits the 5,246,976-parameter projector.
Use one full meta parent and object identity for sharing. Keep FLOPs
per execution and never infer parent work by adding components. The
native validator checks completeness but accepts an expanded count
below the traced count. Check comparable counters without requiring
optional measurements. Leave existing wire formats unchanged.

- [x] **T254** *(DONE)* T253. Reconcile Qwen2-Audio towers, projector, token table and head. Exercise tied and untied controls, omissions and compensated role errors. Retain Whisper and VL checks. — Both builds passed 123 verifier tests and both native speech replays. All 8,397,094,912 parent parameters were accounted for. A standalone tied head differed from the actual parent by 639,107,072 parameters.
- [x] **T255** *(DONE)* T254. Check traced versus expanded FLOPs for folded and unfolded traces. Verify negative and partial cases, both full test suites, warning origins, native replay, compatibility and cross-build drift. — Both builds passed 509 tests, the same 19 reviewed warnings, Pyright on 13 files and 54 CLI controls each. Rust passed 84 CLI and 25 pure evidence tests. All 64 reports validated, retaining the 60 original files byte for byte with ten expected cross-build differences.

## P49 — Expand strict Atlas checks by task

**Progress** — **2/2 external tasks complete** (A41–A42).

### Design for the current version

The 15-card replay covers 403 of 464 applicable groups. Eight additional
text candidates have 40 field comparisons and three have independent
task evidence. Review identities, task outputs and available fields
before requiring additional comparisons. Keep the original denominator
and publish the extra task coverage separately. All P49–P51 changes
belong in the offline Atlas consumer. Leave cards, flags and site intact.

| ID | State | Dependency and acceptance |
| --- | --- | --- |
| A41 | DONE | T255. Select independently supported candidates and require the pinned inputs, tasks and comparable fields. Prove that a different identity, wrong task or missing field fails locally. — All 15 extra checks passed across three tasks, alongside the original 108 rows. Each changed and each removed field failed locally. All 102 consumer tests passed. |
| A42 | DONE | A41. Replay both builds and changed captures, report new strict checks by card and exclusion reasons. Retain the 15 original cards, 706 references and all existing task checks. — Both builds passed the original 1,963 rows' strict policy, all 706 references and 108 task controls. A changed capture with three one-parameter errors identified exactly three task fields and exited 1. All 103 tests passed. |

## P50 — Verify the scope of benchmark claims

**Progress** — **2/2 external tasks complete** (A43–A44).

### Design for the current version

Fourteen matching numbers lack splits. The English Whisper claim adds
WER to a source about errors. Preserve explicit evidence for the metric,
baseline, dataset, version, split and settings in each language. An
unspecified condition cannot be supplied by another mention.

| ID | State | Dependency and acceptance |
| --- | --- | --- |
| A43 | DONE | A42. Distinguish unsupported specificity from conflicting values and missing conditions. Test bilingual Whisper claims and explicit, comparable controls. — All 104 tests passed. The 22 citations retain 21 incomplete comparisons and one unsupported WER attribution. Complete controls distinguish changed baselines, splits and conflicting scores. |
| A44 | DONE | A43. Replay all mentions and references. Detect changed metrics, baselines and splits without promoting incomplete comparisons or changing the cards. — Replayed 14 mentions, 22 citations and 13 originals. The review list isolates the English Whisper metric at L131–132. No incomplete score was promoted. All 105 tests passed. |

## P51 — Verify directed paths in teaching diagrams

**Progress** — **2/2 external tasks complete** (A45–A46).

### Design for the current version

The 26 reviewed paths do not cover every edge in the 15 diagrams.
Use the actual graph exports and curated node roles for a small
independently supported path. Account for direction, branch and
component. Keep unmapped edges visible. Model Evidence alone lacks
operator edges and cannot prove connectivity.

| ID | State | Dependency and acceptance |
| --- | --- | --- |
| A45 | DONE | A44. Bind a reviewed diagram path to its operator path and report the observed endpoints. Test reversed, bypassed and missing edges with a valid control. — The classifier matched two teaching edges and eight operator nodes. Two reversed edges and seven removed graph edges failed. The reranker passed and all 106 consumer tests passed. |
| A46 | DONE | A45. Replay both builds. Report checked and uncovered edges separately and preserve all existing paths. Keep whole-graph claims unsupported without complete mappings. — Both builds verified two of 20 MNLI edges, the original 26 paths and 706 references. Bypassing the classification head lost only the MNLI path. Both reranker checks and 106 consumer tests passed. |

## P52 — Rehearse public distribution and SDK use

**Progress** — **2/2 engine tasks complete** (T256–T257).

### Design for the current version

P46 ran readers from a checkout. Test installed artifacts outside
the source tree, including the new verification cases. Separate the
public protocol from private Atlas decisions. Prepare release evidence
locally. Version changes, tagging, publishing, merging and pushing
remain outside this plan.

- [x] **T256** *(DONE)* A46. Exercise the Python wheel and packaged Rust reader outside the checkout with valid and invalid v1 inputs. Check package contents and document the commands and compatibility limits. — The installed wheel and unpacked crate passed both 32-report replays. The crate passed 46 pure tests plus two reader tests. Both builds rejected changed speech lengths and inconsistent compute.
- [x] **T257** *(DONE)* T256. Run final offline gates on both framework builds. Record the tested versions, artifact checks, coverage changes, unresolved gaps and release blockers without publishing. — Both builds passed 509 Python and 84 Rust tests, with the same 19 warnings. All 64 reports and the installed readers passed. The 15-card baseline remains 403/464 with 61 gaps. Fifteen extra task fields passed separately. No artifacts were published.

## P53 — Bind evidence to one repository revision

**Progress** — **2/2 engine tasks complete** (T258–T259).

### Design for the current version

At P52 each build had 32 weak-identity reports and 41 traces with absent
checkpoint coverage and partial compute. These configuration replays are
useful negative controls. Keep them unchanged. A Transformers load resolves
a commit, while Hub discovery, JSON and header reads can follow a moving
default branch. Use the existing request scope for a single resolution per
repository. The aggregate header API only serves main. Do not use it for a
pinned request. Test identity independently on actual cached snapshots.

- [x] **T258** *(DONE)* Bind discovery, config, manifests and single or sharded metadata to the same resolved Hub commit. Exercise a moving ref, separate requests and unresolved/local inputs. Retain adapter isolation. — Both moving-ref controls failed before the fix. Both builds passed 139 config and repository tests. Pinned requests bypass the main-only aggregate endpoint.
- [x] **T259** *(DONE)* Replay cached generative model snapshots through native export and strict source verification on both builds. Check revision, repository and byte mutations. Keep absent, archived and captured identities distinct. — Each build captured 7/7 cached config identities and rejected 21 substitutions. Removing the revision yielded archived with the lock and missing without it. This separate replay has no weight evidence.

## P54 — Verify checkpoint geometry without weight payloads

**Progress** — **2/2 engine tasks complete** (T260–T261).

### Design for the current version

Local shard discovery checks tensor ownership. Remote discovery currently
merges dictionaries before checking the index. A duplicated tensor can
overwrite a previous observation. Validate each observed shard against the
index before combining results, also when filling a partial cache. Measure
native geometry separately from provenance, using dense and tied controls.

- [x] **T260** *(DONE)* T258. Reject missing, duplicate, misplaced and unexpected names in observed shards. Retain partial discovery for unreadable shards. Check the local, remote and request-cache paths. — Eleven failing controls now pass, including a retry after a corrupt shard. Both builds passed 153 tests. Pyright on the probe and tests went from 12 errors to zero.
- [x] **T261** *(DONE)* T260. Exercise native header-only export for Qwen3 and tied GPT-2 against independent full-depth parameter counts. Mutate geometry without changing storage size. Check available original headers independently of synthetic controls and report limits. — Both builds accepted three synthetic trace inventories and rejected three equal-size transpositions. Separate original Qwen3 headers matched 399/399 and 398/398 tensors across nine shards. Checkpoint revisions remain unknown.

## P55 — Verify attention cost and compute coverage

**Progress** — **2/2 engine tasks complete** (T262–T263).

### Design for the current version

The attention estimator derives the number of score rows solely from the
query. A singleton query batch or head can expand at execution. Verify
against PyTorch CPU and meta shapes, counting the two dense matrix products
separately from softmax. The native exporter currently treats any positive
counter on a non-layout op as measured. Tighten that claim on graph export
without changing the v1 schema or declaring existing partial traces complete.

- [x] **T262** *(DONE)* Reproduce broadcast SDPA with differing value width. Verify the matrix FLOPs and dense reference work for batch and head expansion. Preserve GQA, invalid and dynamic controls. — Six failing checks now pass. All 64 small CPU batch/head combinations matched PyTorch. Both builds passed 48 focused tests including asymmetric GQA and V-only expansion.
- [x] **T263** *(DONE)* T262. Exercise positive counters on opaque operators, incomplete observations and inconsistent matrix products. Only certify supported work with checkable inputs. Retain valid layout and matrix controls. — The original exporter marked opaque work with 48 FLOPs complete. It now stays partial, including invalid dimensions, counts and overflow. All 25 pure Rust evidence tests, formatting and Clippy passed.

## P56 — Qualify the generative verification baseline

**Progress** — **1/1 engine tasks complete** (T264).

- [x] **T264** *(DONE)* T259, T261, T263. Run both offline suites, native readers and conformance. Compare the original 32 reports per build and report additional identity, storage and compute results separately. Document gaps, versions and reproducible commands. — Each build passed 527 Python and 84 Rust tests, 19 reviewed warnings and Pyright on 16 files. All 64 baseline reports matched P52 byte for byte. The seven captured snapshots and header controls are separate. See [the verification record](calibration/verification.md#generative-model-verification-after-p52).

### Next priorities after measurement

Keep independent full-depth parameter and buffer controls for dense, MoE,
hybrid and tied models. Expand component reconciliation first where a
projector, expert, shared table or task head is missing. Cover vision and
audio injection in VLM and Omni, then diffusion, video and action modules
using pinned official inputs. For compute, prioritize unmeasured operators
seen on real traces and check folded versus full-depth totals. Retain
separate downstream tracking for the 61 Atlas groups. Classic-only loaders,
protocol changes for a single consumer and registry publication are outside
this plan.

## P57 — Audit generative model declarations

**Progress** — **2/2 engine tasks complete** (T265–T266).

### Design for the current version

On both P56 builds a DeepSeek-V3 config with 256 routed experts and an
unrelated `num_experts=8` reported eight. Qwen3 MoE and Mixtral also lost
conflicting counts during normalization. A Qwen3 model accepted eight query
heads and three KV heads at preparation. Qwen3-Next accepted eight value
heads for three key heads. A zero attention interval raised a division error.

Use the existing raw declaration check, effective folding checks and field
source map. Resolve the selected official child before comparing aliases.
Use the public verifier against the raw input and independent full-depth
meta modules. Keep these checks scoped to the paths the model executes.
No new registry, dependency or protocol version is needed. For each step
run focused controls on both builds and record the scope of wider replays.
Keep the P56 negative evidence controls and the separate Atlas backlog.

- [x] **T265** *(DONE)* Resolve routed expert counts and Top-K against the official configuration class before normalization. Detect conflicting aliases, ignore unrelated keys, and verify declared, nested, effective and default sources against router shapes. — Seven failing controls reproduced on both builds. Each passed 250 config and verifier tests. The Rust export distinguished a declared router alias from a default Top-K. DeepSeek now reports all 256 gate rows.
- [x] **T266** *(DONE)* Check the head ratios used by grouped attention and gated linear attention. Validate the active schedule, positive dimensions and derived interval before folding. Exercise MHA, MQA, GQA, mixed and inactive branches in both environments. — Both builds reproduced 12 failures and passed 152 targeted tests. Checked Qwen3 MHA, MQA and GQA against official projections and mixed linear/full schedules against both folding modes.

## P58 — Reconcile full-depth inventories

**Progress** — **1/1 engine tasks complete** (T267).

- [x] **T267** *(DONE)* T265. Compare a nonuniform sparse schedule with the official full stack by tensor name, shape, dtype, ownership and buffer persistence. Test one expert, dense exceptions and misleading schedule fields. Preserve shared embedding controls. — Nine controls failed before the fix. Both builds passed 34 targeted tests. A six-layer one-expert case now counts 175,296 unique parameters instead of 230,400, with tied embeddings and buffers verified separately.

## P59 — Verify sparse routing and hybrid state

**Progress** — **1/1 engine tasks complete** (T268).

- [x] **T268** *(DONE)* T266, T267. Check DeepSeek group selection and MLA widths against the actual router and KV geometry. Check a mixed linear and full attention stack at two cache lengths. Reject incorrect routing and state shapes even at equal element counts. — Both builds reproduced 13 rejected-config cases and passed 29 Python controls at cache lengths 5 and 13. Two Rust integration tests now catch equal-size cache changes. All four decode tests passed per build, with 84 Rust CLI tests, three Clippy checks and wasm32 on the lock.

## P60 — Verify multimodal parent connections

**Progress** — **1/1 engine tasks complete** (T269).

- [x] **T269** *(DONE)* T267. Compare visual and audio injection with the official parent on pinned VL and Omni inputs. Verify the relevant projector, replacement and downstream text path. Reject same-width substitutions and keep uncovered branches explicit. — Both builds passed 24 path tests and Pyright. On the pinned Thinker graph, swapping [50, 3584] features, changing the token or bypassing the audio scatter failed. These controls use representative layers and static packing.

## P61 — Bind checkpoint and config evidence

**Progress** — **1/1 engine tasks complete** (T270).

- [x] **T270** *(DONE)* T265. Inventory local immutable snapshot metadata. Test a same-revision configuration and header pair and reject mixed commits or missing evidence. Report authenticated real samples separately from controlled transport tests. Keep weight payloads out of scope. — Both builds passed 156 tests. Controlled Qwen2 headers matched a full reference, and mixed repositories, revisions and mode inventories failed. None of 86 cached config snapshots supplied a qualifying native generative checkpoint.

## P62 — Measure missing arithmetic and cache work

**Progress** — **1/1 engine tasks complete** (T271).

- [x] **T271** *(DONE)* T268. Rank unmeasured arithmetic in the original cohort and verify the leading supported case against a CPU reference. Compare folded and full-depth work, separating MACs, other arithmetic and cache storage. Preserve partial coverage for unsupported operations. — Both builds found 38 floating negations and one integer position operation. The Qwen3 CPU counts matched folded and full-depth traces. Each passed 581 Python and 84 Rust CLI tests with 19 reviewed Python warnings. [Replay and limits](calibration/verification.md#p62-replay).

## P63 — Expand diffusion and generation checks

**Progress** — **1/1 engine tasks complete** (T272).

- [x] **T272** *(DONE)* T269. Compare official image, video and audio generation components with unfolded references. Vary frames, resolution or duration and test a damaged conditioning path for each supported scope. — Six Diffusers geometry cases matched unfolded work and independent full-depth parameters on each build. Swapped attention ports and chained K/V projections failed in all six. Both builds passed 38 tests and Pyright. [Scope](calibration/verification.md#diffusion-conditioning-after-p62).

## P64 — Verify action generation

**Progress** — **1/1 engine tasks complete** (T273).

- [x] **T273** *(DONE)* T272. Exercise an offline supported VLA with independently checked action horizon, output width and context. Test a changed projection and an unsupported action component. — Both builds passed 42 tests and native validation. X-VLA now matches 92,734,976 unfolded matrix FLOPs and the CPU action horizon, context and width. The loader retains 60 pre-existing Pyright diagnostics. [Scope](calibration/verification.md#x-vla-action-prediction).

## P65 — Broaden the pinned cohort

**Progress** — **1/1 engine tasks complete** (T274).

- [x] **T274** *(DONE)* T271–T273. Count distinct revision-pinned public generative configurations by architecture and task. Work toward 100 configs in batches, retaining every missing, failed, unsupported or skipped sample in the denominator. Keep synthetic fixtures separate. — First batch recorded 44 non-gated generative candidates across 35 families toward 100. Both builds passed 15 of the 20 additional cases and 129 unit tests. Batch exits remain nonzero. [Breakdown](calibration/verification.md#generative-cohort-first-expansion).

## P66 — Measure mutation detection

**Progress** — **1/1 engine tasks complete** (T275).

- [x] **T275** *(DONE)* T274. Quantify missed mutations and false alarms by field and family. Include unchanged, absent, swapped and equal-size substitutions. Exclude inapplicable checks explicitly. — Identical results on 44 components across 33 families. No false alarms in 298 unchanged comparisons. Detected 298 changes, 298 losses, both fields in 16 swaps and 42 equal-size cases. [Denominators](calibration/verification.md#mutation-measurements-after-p65).

## P67 — Qualify both readers and framework builds

**Progress** — **1/1 engine tasks complete** (T276).

- [x] **T276** *(DONE)* T275. Replay the original cohort and additions in both environments. Verify native and Python readers, document per-field differences and remaining gaps, and check old documents. No publication. — Both builds passed 595 Python and 84 Rust CLI tests, with 19 reviewed Python warnings. Each validated 47 documents and reproduced all 32 P62 reports. The same ten measurement differences remain. [Results and limitations](calibration/verification.md#p67-reader-comparison).

## P68 — Diagnose the five unavailable snapshots

**Progress** — **1/1 engine tasks complete** (T277).

### Design for the current version

[P67](calibration/verification.md#p67-reader-comparison) left five inputs
unverified, zero matching native checkpoints in the cache and 30 additional
traces with partial compute. The first batch covers 44 eligible inputs
toward 100. The nine-field comparator cannot certify all architecture
semantics. Keep the current GraphIR and Model Evidence formats, offline
defaults and separate consumer. Do not add classic-network special cases.

For P68–P77 use the existing replay, verifier and official unmodified
implementations. Validate each change on both builds with clean, damaged
and missing evidence. Record the commands, scope, identities and failures in
[verification](calibration/verification.md). Use public, immutable metadata
only for new captures. Never load payloads or run remote code. If a source
is unavailable, leave its acceptance criterion open and continue independent
checks. P68–P71 take precedence over breadth. P76 is isolated maintenance.

- [x] **T277** *(DONE)* P67. Reproduce all five exclusions in the 20-pin batch against direct official config loading. Distinguish access, missing mappings, upstream rejection and tracer failures. Retain the original input, nonzero failure status and all successful reports. — Both builds passed five tests. All 20 statuses and 15 successful reports per build matched P67. The five unavailable inputs stopped before tracing and both batches exited 1. [Attribution](calibration/verification.md#p68-failure-attribution).

## P69 — Check real checkpoint metadata

**Progress** — **1/1 engine tasks complete** (T278).

- [x] **T278** *(DONE)* T270. Capture at least one real public native generative config and complete Safetensors header at one commit. Compare names, shapes, storage and shared weights with an independent full meta model. Exercise strict verification in both modes, mixed revisions, missing evidence and a wrong shape. Make the metadata replayable offline. — Both builds passed 166 tests and native paired replays. One captured Qwen2.5 checkpoint matched all 290 tensors and 494,032,768 parameters. Activation differences remain for P74. [Evidence](calibration/verification.md#p69-real-config-and-header).

## P70 — Audit routed and recurrent parameters

**Progress** — **2/2 engine tasks complete** (T279–T280).

- [x] **T279** *(DONE)* T268. Check routed, shared and dense parameter counts per token in MoE with MLA against official full-depth tensors. Vary Top-K and check an invalid declaration. Keep logical active counts distinct from physical storage. — Both builds passed 28 DeepSeek config tests and preserved all additional batch reports. The V2 control now counts 838,592 parameters instead of 788,928. [Routing](calibration/verification.md#p70-deepseek-routing).
- [x] **T280** *(DONE)* T279. Compare SSM and hybrid full-depth inventories, state dimensions and active counts with official modules. Include uneven layer schedules and invalidate a damaged state or unsupported inference. — Eight tests passed per build. The three-layer BF16 Mamba2 case now includes 24,576 missing state bytes. Native validation rejected a transposed output in both precisions. [Measurements](calibration/verification.md#p70-recurrent-state-and-active-counts).

## P71 — Reconcile multimodal parents

**Progress** — **1/1 engine tasks complete** (T281).

- [x] **T281** *(DONE)* T269. Verify VLM and Omni parent totals against unique official parameters, including connectors, tied embeddings and task heads. Check equal-width path substitutions and missing projection evidence. Report the actual parent scope. — Both builds passed 161 verifier and path tests. The 8,931,813,888-parameter Thinker excludes speech synthesis. Standalone audio retains unknown parent coverage. [Scope](calibration/verification.md#p71-multimodal-parents).

## P72 — Extend semantic mutation coverage

**Progress** — **1/1 engine tasks complete** (T282).

- [x] **T282** *(DONE)* T275. Add architecture-specific mutations beyond the nine dimensions. Report denominators, false positives and missed changes for applicable, absent and conflicting declarations without weakening existing thresholds. — Both builds detected 156 additional field changes, 156 losses, 23 conflicting rotary bases and three reordered schedules. No false alarms across 454 comparable observations. [Results](calibration/verification.md#p72-semantic-mutations).

## P73 — Reach 100 generative candidates

**Progress** — **1/1 engine tasks complete** (T283).

- [x] **T283** *(DONE)* T277. Pin 56 more distinct eligible public generative configs. Deduplicate against the first 44, verify commit and digest, replay in both environments and report failures and exclusions separately by task and family. — Both builds passed 50 of 56, with five failures and one unsupported architecture. Python and Rust agreed on all 50 profiles. [Breakdown](calibration/verification.md#p73-generative-cohort).

## P74 — Verify compute and cache scaling

**Progress** — **1/1 engine tasks complete** (T284).

- [x] **T284** *(DONE)* T280. Compare prefill and decode at multiple sequence and cache lengths with independent operator formulas and official state sizes. Separate MACs, scalar work, cache storage and unknown operations. Detect a corrupted measurement. — Each build passed 156 tests. Four Qwen3 cases matched independent MACs and official cache sizes. Grouped attention reproduced both P69 activation totals offline. [Results](calibration/verification.md#p74-attention-and-cache-scaling).

## P75 — Expand real generation pipelines

**Progress** — **1/1 engine tasks complete** (T285).

- [x] **T285** *(DONE)* T272–T273. Add revision-pinned image, video, audio generation and VLA configs. Check input geometry, conditioning, outputs and parameter totals against official components. Retain unavailable tasks and distinguish component from pipeline coverage. — Each build passed 46 focused tests and four real component checks. Three missing files and one changed digest failed independently. [Scope](calibration/verification.md#p75-pinned-generation-components).

## P76 — Resolve existing quality diagnostics

**Progress** — **1/1 engine tasks complete** (T286).

- [x] **T286** *(DONE)* P67. Reproduce the 60 LeRobot type diagnostics, 19 formatting findings and 19 reviewed warnings. Fix actionable causes without blanket suppression, check optional dependencies and document any upstream remainder. — Both builds cleared 60 diagnostics and passed the missing-extra checks. Ruff passed on 49 files. All 19 reviewed upstream warnings remain visible. [Results](calibration/verification.md#p76-diagnostics).

## P77 — Qualify the integrated candidate

**Progress** — **1/1 engine tasks complete** (T287).

- [x] **T287** *(DONE)* T277–T286. Run both Python and native suites, old and new evidence readers, drift and mutation checks. Publish local accuracy and coverage denominators, version differences and open blockers. No merge, push, tag or release. — Each build passed 630 Python tests, four pinned components and 84 Rust CLI tests. All 97 reports validated. Controlled changes and losses were detected for 988 fields. Ten public inputs remain unverified and all 171 traces retain partial compute. [Qualification](calibration/verification.md#p77-integrated-verification).

## P78 — Preserve exact config numbers across native export

**Progress** — **1/1 engine tasks complete** (T288).

### Design for the current version

[P77](calibration/verification.md#remaining-blockers) found four failures
with an available official class and replayable config. Compare the same
immutable inputs on the lock and local checkout. Resolve the smallest
proven discrepancy at its source. Preserve raw declarations, provenance,
strict comparisons, both contracts and the original 75-input denominator.
Never fill missing observations from the expected config. Do not invent
class aliases or run remote code to recover the other six candidates.

Use a native round-trip test for the one-bit rotary error. Compare old
schedule names with the actual ordered blocks. Verify the dense and routed
Granite branches by summing independent full-depth meta parameters. Check
StarCoder2's activation against the official MLP and expose unused metadata.
Add controls for altered and absent evidence. Keep the original mutation
gate independent of the new cohort. Record measured outcomes and remaining
limitations in [verification](calibration/verification.md). No changes to
downstream policy, classic networks, remote snapshots or weight payloads.

- [x] **T288** *(DONE)* T287. Reproduce StarCoder2 3B's rotary error through native JSON ingestion and export. Preserve adjacent binary64 values without tolerance. Check the pinned two-mode report and native readers. — Both builds passed 26 native evidence tests and strict StarCoder2 3B replay. Adjacent rotary values still conflict. [Results](calibration/verification.md#p78-native-numeric-fidelity).

## P79 — Reconcile Granite hybrid schedules

**Progress** — **1/1 engine tasks complete** (T289).

- [x] **T289** *(DONE)* T288. Compare Granite Tiny's legacy names with official effective layers. Retain original declarations and indices. Test mixed spellings, reorder, missing observation and an unrelated family. Check both modes. — Both builds passed 132 verifier tests and strict Granite Tiny replay. The four attention indices agreed across builds. [Results](calibration/verification.md#p79-granite-schedule).

## P80 — Verify disabled and active expert routing

**Progress** — **1/1 engine tasks complete** (T290).

- [x] **T290** *(DONE)* T289. Verify Granite Micro's explicit zero pair, dense shared MLP and Tiny's routed bank against official full-depth models. Keep positive-only evidence dimensions, reject inconsistent counts and detect contradictory routing evidence. Verify unique and active counts in both modes. — Both builds passed 319 focused tests. Independent full models matched 3,191,396,096 unique parameters for Micro and 6,939,037,248 for Tiny. [Results](calibration/verification.md#p80-granite-routing-and-inventory).

## P81 — Attribute StarCoder2 activation correctly

**Progress** — **1/1 engine tasks complete** (T291).

- [x] **T291** *(DONE)* T288. Check the consumed activation and source against the official StarCoder2 MLP. Preserve contradictory extra declarations for inspection, reject a wrong effective value, distinguish absent declarations and protect other families. — Both builds passed 330 focused tests. The official layer comparison also exposed an omitted normalization epsilon on 3B and 15B. Three pins passed two-mode replay. [Results](calibration/verification.md#p81-starcoder2-activation-and-normalization).

## P82 — Enforce the second mutation baseline

**Progress** — **1/1 engine tasks complete** (T292).

- [x] **T292** *(DONE)* T289–T291. Replace the manual P77 expansion count with a repeatable offline scoring command. Bind each captured report to its pinned config. Retain unavailable candidates, test lost coverage and fail on regressions without diluting the first gate. — Nine tests passed per build. The second gate passed 583 comparable fields and rejected the old 50-report batch. The original 454-field gate was unchanged. [Commands](calibration/verification.md#p82-expansion-mutation-gate).

## P83 — Requalify both builds

**Progress** — **1/1 engine tasks complete** (T293).

- [x] **T293** *(DONE)* T288–T292. Replay the original suite and both expansions, run Python and Rust checks and both readers, compare drift and mutation counts. Document exact gains, residual failures, exclusions and partial compute. No merge, push, tag or release. — Both builds passed 651 Python and 85 Rust CLI tests. The strict rate rose to 69/75 with six unresolved public inputs. All 1,037 single changes and losses were detected. All 179 traces retain partial compute. [Results](calibration/verification.md#p83-integrated-verification).

## P84 — Preserve official expert schedules

**Progress** — **1/1 engine tasks complete** (T294).

### Design for the current version

On P83, adding a foreign all-dense `mlp_layer_types` to the four-layer
Dots1 fixture collapsed three routed blocks into a single dense
representative. LFM2 MoE also merged different FFNs. Use the block
selector read by each official implementation. DeepSeek V3.2 consumes
its explicit dense/sparse list. Keep the official group limits and
distinguish the dense Granite variant.

Both initial full-depth meta checks matched unique and active totals
on all 69 successful pins. Only 11 of 18 routed models exposed expert
widths. Extend the existing shape checks for DeepSeek V3.2, Dots1,
Qwen2 MoE, LFM2 MoE, OLMoE, Granite MoE and Granite MoE Hybrid.
A single gated shared MLP can be wider than one routed expert. Only
divide widths when the official implementation concatenates experts.
Use raw declarations separately for comparison. Unknown projections
remain unverified. Reuse Model Evidence v1 and keep GraphIR unchanged.

Use the locked build and the local Transformers checkout. Recheck
folded counts independently using the original config, full layers
and unique parameter objects on meta. Retain the 75 public candidates
and one separate gated skip. Keep prior reports readable. Do not
change downstream policy, execute remote code or fetch weight payloads.
Record commands and measurements in [verification](calibration/verification.md).

- [x] **T294** *(DONE)* T293. Compare Dots1, LFM2 MoE, OLMoE, Granite and DeepSeek V3.2 block selection with full official models. Ignore unrelated schedule keys and reject invalid consumed schedules or group capacity before folding. Exercise folded and unfolded paths. — Both builds passed 196 config tests. Seven official models matched the expanded expert indices and layer parameter counts with folding on and off.

## P85 — Recover expert projection evidence

**Progress** — **1/1 engine tasks complete** (T295).

- [x] **T295** *(DONE)* T294. Check routed and shared projections in all seven missing layouts using native export. Require every sparse representative and both modes to agree. Exercise absent, inconsistent and dense controls. Keep v1 optional fields and provenance. — Both builds passed 36 native evidence tests and 18 routed replays. Seven reports gained exactly three dimensions and their sources. All prior routed measurements were stable.

## P86 — Verify expert dimensions against raw configs

**Progress** — **1/1 engine tasks complete** (T296).

- [x] **T296** *(DONE)* T295. Independently compare the consumed width and shared count declarations and derived totals. Test missing, altered, invalid and irrelevant keys. Keep dense Granite separate. Recalculate and enforce both mutation baselines and the exact unavailable sets. — Both builds passed 156 tests. The gates rejected four and nine missing measurements in P83 and passed 458 and 592 comparable fields on the new reports.

## P87 — Check full-depth parameters on every successful pin

**Progress** — **1/1 engine tasks complete** (T297).

- [x] **T297** *(DONE)* T296. Require an independent official meta inventory for each passing causal replay. Check class, unique parameters, embedding sharing, routed banks and active totals. Reject a one-unit error, missing proof, unexpected layout or wrong identity. Retain failures in the denominator. — All 69 existing captures in each build matched the new full-model checks. Eleven tests per build passed, including altered, missing and unexpected expert data.

## P88 — Qualify the integrated MoE changes

**Progress** — **1/1 engine tasks complete** (T298).

- [x] **T298** *(DONE)* T294–T297. Run both Python and Rust suites and offline replays. Compare P83 reports, reader compatibility, mutation results and cross-build drift. Record exact scope and unresolved cases. No merge, push, tag or release. — Both builds passed 670 Python and 87 Rust CLI tests. All 69 successful captures matched full model inventories and all 1,050 field changes and losses were detected. The same six public cases remain unresolved. [Results](calibration/verification.md#p88-integrated-verification).

## P89 — Verify LFM2 feed-forward widths

**Progress** — **1/1 engine tasks complete** (T299).

### Design for the current version

P88 reported LFM2-350M and 1.2B intermediate sizes of 6,656 and 12,288
as defaults. Both official meta builds use 4,608 and 8,192 channels.
The two raw configs use `block_ff_dim` and enable adjustment. The 2.6B
control disables adjustment and uses 10,752 channels. Observe the
projections and independently derive the expected width from the source.
Keep missing inputs unknown and distinguish LFM2 MoE.

The pinned Nemotron Nano has 56 blocks, no router, and separate MLP and
Mamba activations. Its P88 report carries eight default experts and
top-k two, omits the MLP activation and cites an unused epsilon key.
Respect the actual block selection and retain irrelevant declarations
for diagnosis. Require an explicit dense schedule and parameter evidence
to confirm inactive routing.

P88 also left six declared schedules unchecked. Compare alternate lists,
indices, intervals and patterns against every expanded position. Preserve
the original declarations. Keep GraphIR and Model Evidence v1 compatible.
Use the locked build and the local Transformers checkout offline. Do not
load weight payloads, execute remote model code or change downstream rules.

- [x] **T299** *(DONE)* T298. Measure LFM2 dense FFN widths in folded and full models. Check the legacy and modern keys, scaling, truncation, alignment, provenance, missing declarations, conflicts and invalid inputs against official projections. — Both builds passed 360 targeted tests and all three pinned LFM2 replays. The 350M and 1.2B widths are now 4,608 and 8,192. The 2.6B control retained 10,752.

## P90 — Respect Nemotron-H block selection

**Progress** — **1/1 engine tasks complete** (T300).

- [x] **T300** *(DONE)* T299. Separate dense and routed Nemotron-H schedules. Check MLP activation and normalization against the official modules. Require supporting inventory for inactive routing and fail positive or contradictory observations. Preserve routed controls. — Both builds passed 365 targeted tests. The Nano pin passed both modes with relu2 and no router dimensions. A routed control retained its four experts and top-k two.

## P91 — Verify alternate hybrid schedules

**Progress** — **1/1 engine tasks complete** (T301).

- [x] **T301** *(DONE)* T300. Compare ordered layers for LFM2, Nemotron-H, Bamba, Zamba and Qwen3-Next from their consumed declarations. Cover explicit precedence, missing depth or evidence, invalid inputs, position swaps and unrelated keys. — Both builds passed 382 focused tests. Six additional declared schedules matched, rejected swaps and reported missing types. The expansion score still flags the two newly inapplicable router fields pending T302.

## P92 — Enforce independent hybrid evidence checks

**Progress** — **1/1 engine tasks complete** (T302).

- [x] **T302** *(DONE)* T299–T301. Check full-depth projection and router evidence against the official meta inventory. Recompute both mutation baselines, demonstrate rejection of stale or altered measurements and protect the existing candidate sets. — Fourteen tests passed per build. Scoring accepted 460 and 599 fields, rejected stale P88 expansion reports and verified four inapplicable router fields against positive and missing controls.

## P93 — Qualify hybrid architecture evidence

**Progress** — **1/1 engine tasks complete** (T303).

- [x] **T303** *(DONE)* T299–T302. Run both offline Python and Rust suites, replays, readers and cross-build comparisons. Record actual changes, unresolved cases and exclusions. No merge, push, tag or release. — Each build passed 712 Python and 87 Rust CLI tests. Both identified 1,059 changed and 1,059 missing values. The strict rate remained 69/75 with no new cross-build differences. [Results](calibration/verification.md#p93-integrated-verification).

## P94 — Verify DeepSeek-V4.1-Flash from official sources

**Progress** — **2/2 engine tasks complete** (T304–T305). **P0**

### Design for the current version

P93's [batch](tests/generative_cohort.py) stops at `CONFIG_MAPPING`
before it can inspect DeepSeek-V4.1-Flash. Both tested builds lack
`deepseek_v41`. The [pinned release][v41-root] already supplies a
[technical report][v41-report], [model config][v41-config],
[inference config][v41-args], [reference implementation][v41-model]
and checkpoint index. Start here. New generative architectures can
enter verification directly through their authors' implementation.

Use the revisions and raw hashes in the [first](tests/fixtures/generative-pins.json)
and [second](tests/fixtures/generative-expansion.json) batches. Record the
paper version and section for architectural intent, the code commit and
symbol for behavior, and the model revision, path and byte digest for
each artifact. Check names against the index and shapes and dtypes
against actual headers. Two configs from one release can expose a
disagreement but cannot independently prove runtime behavior.

Start with an offline comparison of local files. Reuse
[`trace_nn_module`](src/llm_dag_tracer/tracer.py) for reviewed local
PyTorch modules and [`verify_sources`](src/llm_dag_tracer/verify.py)
for captured reports. Keep family-specific logic local. Do not add a
plugin framework, import downloaded code, fetch weight payloads or
require a GPU for the default suite. Record static findings separately
when a kernel cannot run on meta. Keep the [v1 source rules](docs/model-evidence-v1.md)
and old readers intact. Review any necessary schema change with both
readers before emitting new fields.

For each task, reproduce the gap first. Test a real pin, one changed
fact, missing evidence and a neighboring model. Name the exact source
and component on disagreement. Preserve both claims on conflict and
keep missing evidence unknown. Record the commands, observed scope and
remaining gaps in [calibration](calibration/verification.md). Take the
next independent task if an input is unavailable. Leave blocked work open.

- [x] **T304** *(DONE)* T303. Add a callable, documented offline comparison of the two V4.1 configs without AutoConfig. Bind the exact revision and both digests. Map nested text and vision keys to `ModelArgs`, including head dimensions, YaRN, routing, quantization and draft settings. Reject a mixed revision and a conflicting alias. Keep model dtype, kernel dtype and expert storage distinct. — All 64 supplied arguments matched. Separate edits and omissions on either side gave conflict and unknown. Both builds passed 410 checks. See [T304](calibration/verification.md#t304-results).
- [x] **T305** *(DONE)* T304. Validate the ordered compression schedule against `Transformer.__init__` and `Attention`. Verify the [causal encoder-decoder][v41-card] split (20 + 20), three additional draft entries and a separate 32-layer vision tower. Derive the CSA2 Full, Reindex and Reuse roles for compressed layers from KV owners `[2, 8, 14, 20]`, eight index sources and candidate source 20. Keep the two initial window-only layers distinct. Reject a dropped draft entry, a same-length swap, duplicate sources and reads before a producer. Include a DeepSeek-V4 control. — Both builds passed 427 checks. All 550 distinct ratio swaps and 55 single deletions were rejected. See the [layer counts](calibration/verification.md#t305-ordered-attention-schedule).

## P95 — Trace the V4.1 backbone, vision path and DSpark

**Progress** — **5/5 engine tasks complete** (T306–T310). **P0**

- [x] **T306** *(DONE)* T305. Reproduce the zero-weight attention path from `Compressor`, `Indexer` and `SharedAttentionRuntime`. Compare per-layer producers and consumers across prefill and decode. Derive the [published][v41-card] 890 bytes/token for global KV independently of allocated buffers, sliding windows and partial compressor state. Preserve any unexplained gap. Test odd and even prefixes and lengths 127, 128 and 129. Reject charging a shared cache to every consumer or dropping a partial group. — Both builds passed 761 tests. The four owners yield 890 packed bytes per token on average. BF16 buffers and partial FP32 groups are separate. See the [cache replay](calibration/verification.md#t306-shared-attention-cache).
- [x] **T307** *(DONE)* T305. Check the backbone's 384 routed experts, top-6, one shared expert, four mHC residual streams and [Engram][v41-engram] tables at layers 1 and 14. Reconcile independent projection and lookup formulas with full-depth meta shapes. Compare prefill and decode activity separately with the published estimates. Distinguish active elements, unique parameters and storage. Test a wrong routing bias, missing table and an image token incorrectly included in an n-gram. — Both builds passed 774 tests and retained 69/75 strict reports. Text inventory includes 551,880,835,184 elements outside the two Engram tables. See [T307](calibration/verification.md#t307-text-backbone-routing-and-engram).
- [x] **T308** *(DONE)* T304. Follow [image packing][v41-image], [ViT and Aligner][v41-vision] into `merge_image_embeddings`. Check patch grids, downsampling, delimiters, newline tokens, image masks and the visual routing bias. Compare text-only and image prefill followed by decode. Reject reordered patches or a bypassed aligner even when shapes agree. — Both builds passed 469 focused tests. Full-depth vision, aligner and delimiters total 485,268,480 elements. See [T308](calibration/verification.md#t308-image-packing-and-the-vision-path).
- [x] **T309** *(DONE)* T305. Verify `forward_spec` separately from ordinary decode. Trace draft inputs from layers 37–39 before their blocks, 128 routed experts with top-3, and the confidence and Markov heads. Check draft embedding and output-head sharing by object identity. Reject post-block taps, duplicated weights and draft work charged to ordinary decode. — The two builds passed 479 focused checks. The three draft stages and heads add 14,225,362,530 unique logical elements. See [T309](calibration/verification.md#t309-dspark-speculative-forward).
- [x] **T310** *(DONE)* T306–T309. Connect reviewed local V4.1 modules to `trace_nn_module` and export GraphIR and Model Evidence through a documented offline example. Test the public entry point with no Transformers mapping. Compare folded results with an independent full-depth reference and record unsupported kernels. Preserve declared and executed classes. Publish component results separately from the original Transformers batch, including when only static checks succeed. — Both builds exported five graphs and three validated component documents, detected all 25 mutations and passed 799 tests. The strict batch remains at 69/75. See [T310](calibration/verification.md#t310-offline-v41-component-evidence).

## P96 — Verify real sharded and mixed-precision checkpoints

**Progress** — **2/2 engine tasks complete** (T311–T312). **P0**

- [x] **T311** *(DONE)* T304. Use [conversion rules][v41-convert] as a naming reference without running conversion. Reconcile the V4.1 index and bounded header reads with logical projections, FP4 experts, FP8 weights and scale tensors, Engram padding and shared draft tensors. Report sampled and complete shard coverage separately. Detect a dropped shard, duplicated tensor, transposed projection or scale counted as a model parameter. — All 48 headers and 96,085 tensors matched. Both builds passed 525 focused tests and reproduced 763,205,315,794 logical parameters. See [T311](calibration/verification.md#t311-v41-flash-physical-and-logical-inventories).
- [x] **T312** *(DONE)* T303. Extend the [paired Qwen check](calibration/verification.md#p69-real-config-and-header) using `repo_probe.py` and `verify.py`. Add real MoE, VLM and hybrid controls, starting with Qwen3-30B-A3B, DeepSeek-OCR and Bamba-9B. Compare each available full inventory with its own pinned headers. Exercise ignored HTTP ranges, stale revisions and incomplete inventories. Replay locally with networking disabled. — Verified 21 headers and two full inventories. OCR covers 90 interface shapes. Both environments passed 809 tests with the strict cohort at 69/75. See [T312](calibration/verification.md#t312-paired-sharded-controls).

## P97 — Resolve Phi-3.5-MoE identity and LongRoPE

**Progress** — **2/2 engine tasks complete** (T313–T314). **P0**

- [x] **T313** *(DONE)* T303. Compare Microsoft's [PhiMoEForCausalLM][phi-src] and the [built-in PhimoeForCausalLM][phi-hf] through `_text_auto_order` and the full inventory. Check task head, biases, routing, packed projections and cache semantics. Both meta builds yielded 32 layers, 16 experts, top-2, width 6,400 and 41,873,153,344 unique elements. Keep both class names and reject lookalikes. Require explicit evidence for any equivalence claim. — Both builds matched 1,957 BF16 tensors across 17 shards. The exact class check still rejects the release spelling. See [T313](calibration/verification.md#t313-results).
- [x] **T314** *(DONE)* T313. Reproduce and remove the LongRoPE meta scalar read for known positions without changing the scaling rule. Compare the short and long factors and scales against a small CPU reference at effective lengths 4,095, 4,096 and 4,097, including cached offsets. Check prefill and decode. Reject a swapped scale or unknown position. Report any class divergence separately and preserve the exact-class baseline. — Both modes matched the built-in CPU reference at 4,095–4,097. The output still uses short frequencies at 4,097. All 69/75 strict passes are unchanged. See [T314](calibration/verification.md#t314-results).

## P98 — Verify DeepSeek-OCR and Unlimited-SVG independently

**Progress** — **3/3 engine tasks complete** (T315–T317). **P1**

- [x] **T315** *(DONE)* T303. Check the [OCR decoder][ocr-lang] and [SVG decoder][svg-lang] against each snapshot's root and `language_config`. Both declare `use_mla=false` and null `kv_lora_rank`. Trace the MHA selection and dense/MoE schedule with their actual defaults. Detect an injected MLA path or swapped context limits (8,192 and 32,768). Preserve the built-in DeepSeek-V2 control. — Both pinned 12-layer eager graphs and the native MLA control passed. The two context limits stayed distinct. See [T315](calibration/verification.md#t315-results).
- [x] **T316** *(DONE)* T303. Compare the [OCR paper][ocr-paper] and [SVG paper][svg-paper] with their respective [OCR][ocr-src] and [SVG][svg-src] implementations. Check SAM features entering CLIP, feature concatenation, the hard-coded 2,048 to 1,280 projector and local/global ordering. Test single and tiled images, a conflicting projector declaration and a same-width feature swap. — Verified four full vision graphs on both builds. Single images use 273 or 1,057 positions and the horizontal pair uses 483. See [T316](calibration/verification.md#t316-results).
- [x] **T317** *(DONE)* T315–T316. Reconcile each full parent inventory with the towers, learned separators, projector and language head. Verify image insertion, prefill and cached decode for each declared class. Remove one component or exchange the two task classes and require failure. A common helper is justified only for behavior both controls demonstrate. — All 2,710 tensors and 3,336,106,240 parameters matched per release. Local prefill and cached decode passed on both builds with no strict promotion. See [T317](calibration/verification.md#t317-results).

## P99 — Verify xLSTM-7b recurrent state

**Progress** — **2/2 engine tasks complete** (T318–T319). **P1**

- [x] **T318** *(DONE)* T303. Compare the [xLSTM 7B paper][xlstm-paper], [NX-AI code][xlstm-src] and [checkpoint config][xlstm-config]. Resolve 32 blocks, head widths, gates, FFN rounding and weight layout. Record chunk, sequence and step kernels separately. Reproduce rejection on both native-only builds. Check an available compatible backend without rewriting the pinned Triton settings. — Both builds rejected all three Triton literals independently. The native control matched 483 FP32 tensors and 6,865,424,896 parameters across six shards. See [T318](calibration/verification.md#t318-results).
- [x] **T319** *(DONE)* T318. Verify full versus folded projection counts and the recurrent state shapes, dtypes and bytes. Compare a short sequence with one-token steps around the 64-token chunk boundary. Reject a missing state or a growing KV estimate. Label alternate-kernel observations separately from the requested backend. — Both modes expanded 11 linear calls to 321 and matched the full inventory. The 96 FP32 states use 134,480,896 bytes per sequence. All native output and state differences stayed below 1e-6. Both builds passed 929 tests. See [T319](calibration/verification.md#t319-results).

## P100 — Preserve OpenELM-270M per-layer dimensions

**Progress** — **2/2 engine tasks complete** (T320–T321). **P1**

- [x] **T320** *(DONE)* T303. Check the [layer-wise scaling paper][elm-paper] and [Apple implementation][elm-src] against all 16 positions. Reconstruct fused QKV rows as `(Q + 2 × KV) × head_dim`, apply the official FFN rounding and verify embedding sharing. Detect a truncated array or swapped profiles that preserve the aggregate count. — The 16 profiles matched 130 FP32 tensors with 271,527,168 unique parameters. Both builds passed 538 checks. All 334 positional edits were localized. See [T320](calibration/verification.md#t320-results).
- [x] **T321** *(DONE)* T320. Compare folded and full-depth meta shapes, parameters and cache bytes per position in both modes. Keep distinct profiles when Q/KV heads change from 12/3 to 16/4 to 20/5. Test a uniform GQA neighbor and reject broadcasting one head count to every OpenELM layer. — The decoder retained 16 distinct blocks. Three attention profiles expanded to the same 51,611,648 parameters and 32,256 FP32 KV bytes per token. Both builds passed 968 tests. See [T321](calibration/verification.md#t321-results).

## P101 — Explain the 603 positions without comparable declarations

**Progress** — **1/1 engine tasks complete** (T322). **P1**

- [x] **T322** *(DONE)* T303. Break down P93's 603 positions by field, family and reason in `tests/evidence_mutations.py`. Separate absent declarations, effective defaults, derivations and proven inapplicability. Start with router and shared-expert fields. Require independent evidence of absence before excluding a dimension. Reconcile all 1,666 positions and retain the 1,059 comparisons and four existing inapplicable controls. — The 98 components retained 1,059 matches and four inactive controls. All 603 remaining positions have reasons across 49 families. Both builds produced identical scores and passed 443 focused tests. See [T322](calibration/verification.md#t322-results).

## P102 — Measure missing arithmetic by operator

**Progress** — **2/2 engine tasks complete** (T323–T324). **P1**

- [x] **T323** *(DONE)* T303. Rank remaining arithmetic gaps on the 179 P93 traces by operator, affected paths and expanded tensor sizes. Separate shape work, fused or opaque kernels and unmeasured arithmetic. Include attention, softmax, normalization, RoPE, routing and recurrent updates. Publish denominators and a reproducible before/after comparison. — Both builds reproduced all 101 P93 reports and 179 paths. The 896 candidate nodes span 110 paths. Linear bias led with 1,162,253,995 expanded outputs on 50 paths. See [T323](calibration/verification.md#t323-results).
- [x] **T324** *(DONE)* T323. Implement the highest-impact measurable gap in `operator_work`. Check tiny CPU references and independent formulas in `tests/test_operator_work.py`, both modes, folded expansion and the Rust reader. Reject double counting inside fused operations. Keep MACs, scalar work and special functions separate and retain partial status for unknown work. — Both builds recovered 1,155,220,139 prefill and 7,033,856 decode bias additions. All matrix and SDPA measurements were unchanged. Both passed 250 focused tests. See [T324](calibration/verification.md#t324-results).

## P103 — Qualify new architectures and preserve strict results

**Progress** — **1/1 engine tasks complete** (T325). **Release verification**

- [x] **T325** *(DONE)* T304–T324. Run the [CI checks](.github/workflows/ci.yml), [two batches](calibration/verification.md#p73-generative-cohort), [mutation gates](calibration/verification.md#p82-expansion-mutation-gate) and [reader checks](calibration/verification.md#model-evidence-v1-conformance) with the lock and local Transformers checkout. Compare against P93, record drift, failure stages and per-source coverage for all six pins. Review class equivalence and any public contract changes independently. No merge, push, tag or release. — Both builds passed 985 Python tests. The same 69/75 strict successes and all 101 P93 reports were preserved. Both reader versions accepted 121 documents per build. The six remaining pins have separate evidence. See [T325](calibration/verification.md#t325-results).

Preserve the original **69/75** strict cohort and gated exclusion for
comparison. A new pass needs captured identity, exact class, prefill 8,
decode after 13 cached tokens and a full official inventory through the
original checks. Retain every failed pin. Report official author-code
replays, static checks, header evidence and synthetic controls separately.
A partial component result cannot promote a parent or a missing trace.

[v41-root]: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/tree/314113f8a7dadb388215396ba5fbee2c610a04d6
[v41-card]: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/README.md
[v41-report]: https://arxiv.org/abs/2609.19969
[v41-config]: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json
[v41-args]: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/config.json
[v41-model]: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py
[v41-engram]: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/engram.py
[v41-image]: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/image_processor.py
[v41-vision]: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/vision.py
[v41-convert]: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/convert.py
[phi-src]: https://huggingface.co/microsoft/Phi-3.5-MoE-instruct/blob/43688451b462a3351d8580625ebe1931adb3986d/modeling_phimoe.py
[phi-hf]: https://github.com/huggingface/transformers/blob/810061e9e7a4f93ba6278e33b05e996a84d1a4e8/src/transformers/models/phimoe/modeling_phimoe.py
[ocr-paper]: https://arxiv.org/abs/2510.18234
[ocr-src]: https://huggingface.co/deepseek-ai/DeepSeek-OCR/blob/9f30c71f441d010e5429c532364a86705536c53a/modeling_deepseekocr.py
[ocr-lang]: https://huggingface.co/deepseek-ai/DeepSeek-OCR/blob/9f30c71f441d010e5429c532364a86705536c53a/modeling_deepseekv2.py
[svg-paper]: https://arxiv.org/abs/2612.24780
[svg-src]: https://huggingface.co/baidu/Unlimited-SVG/blob/b639846504cd82058351bd2db65da17c4a848b6c/modeling_unlimitedsvg.py
[svg-lang]: https://huggingface.co/baidu/Unlimited-SVG/blob/b639846504cd82058351bd2db65da17c4a848b6c/modeling_deepseekv2.py
[xlstm-paper]: https://arxiv.org/abs/2503.13427
[xlstm-config]: https://huggingface.co/NX-AI/xLSTM-7b/blob/9dc507bd0939cf372a4a4f667335651d8e49dddb/config.json
[xlstm-src]: https://github.com/NX-AI/xlstm/blob/b6ef486effc85e8160604a499c004abbd225b824/xlstm/xlstm_large/model.py
[elm-paper]: https://arxiv.org/abs/2404.14619
[elm-src]: https://huggingface.co/apple/OpenELM-270M/blob/e2b9003235d55a404567faf06e74883081c65e65/modeling_openelm.py

## P104 — Compare untested configuration keys

**Progress** — **4/4 engine tasks complete** (T326–T329). **P0**

Follow the [design and acceptance checks](calibration/verification.md#p104-compare-untested-configuration-keys).

- [x] **T326** *(DONE)* T325. Verify Qwen4 MoE text folding and gated expert geometry against the full official model. Compare the two declared widths independently. Reject bad routing totals, incomplete projections and foreign schedules. — The 40-layer text model matched both 512-channel widths on both builds. All 410 focused Python cases and four Rust geometry tests passed. See [T326](calibration/verification.md#t326-results).
- [x] **T327** *(DONE)* T326. Derive the Granite Hybrid shared projection width when routing is disabled. Preserve the routed Tiny control and the distinction between shared width, FFN width and absent routed width. — Both Micro replays recovered one 8,192-channel shared branch. Tiny remained byte-identical. Both builds passed 65 focused Python and five Rust cases. See [T327](calibration/verification.md#t327-results).
- [x] **T328** *(DONE)* T327. Resolve the RWKV single-forward context alias. Test the unused shared width on Qwen3 MoE against the official implementation and retain unconsumed keys in the audit. — Both builds passed 140 focused cases. RWKV matched the 1,024-position declaration. The Qwen3-Coder literal stayed unscored after a three-way full inventory comparison. See [T328](calibration/verification.md#t328-results).
- [x] **T329** *(DONE)* T326–T328. Tighten the mutation gates. Run both builds, compare the 101 original reports with P103 and check old and new readers, the strict cohort, and the remaining field gaps. — Both builds passed 1,003 Python tests. All 1,063 comparisons detected changes and removals. The 69/75 strict result and every operator measure stayed unchanged. See [T329](calibration/verification.md#t329-results).

## P105 — Audit checkpoint evidence in the strict cohort

**Progress** — **2/2 engine tasks complete** (T330–T331). **P0**

Follow the [P105–P112 design and acceptance checks](calibration/verification.md#p105p112-verification-depth).

- [x] **T330** *(DONE)* T329. Audit both original public batches by immutable identity and mode. Reject missing, extra, stale and substituted reports. Keep native weight states and excluded models visible. — Both builds validated 69 captures and recorded 138 absent weight observations. The 179-path operator audits matched P104. See [T330](calibration/verification.md#t330-results).
- [x] **T331** *(DONE)* T330. Pair the two eligible captures with pinned Qwen3 and Bamba archives. Require independent full inventories, matching component observations and storage evidence in both modes. Preserve the native reports and distinguish storage from tracing dtype. — Two archived inventories matched on both builds. The other 67 captures lack a paired inventory here. Altering both Bamba dtype claims failed. See [T331](calibration/verification.md#t331-results).

## P106 — Verify converted MoE checkpoint geometry

**Progress** — **2/2 engine tasks complete** (T332–T333). **P0**

- [x] **T332** *(DONE)* T331. Check each folded Qwen3 expert bank against every original shard matrix. Verify axes, names, dtype, bytes and conversion scope. Fail closed on missing or malformed late experts and unsupported layouts. — Both builds matched 18,432 BF16 matrices and 28,991,029,248 routed elements, with an unfolded mixed-dtype CPU control. See [T332](calibration/verification.md#t332-results).
- [x] **T333** *(DONE)* T332. Include converted layout results in the two-build checkpoint audit. Reconcile all 96 banks with the independent inventory, retain direct shape coverage and verify Bamba and legacy readers. — Both modes reconciled 435 direct names and 96 converted banks. Both environments passed 1,057 tests with the same 19 reviewed warnings as P104. See [T333](calibration/verification.md#t333-results).

## P107 — Verify full layer order and folding

**Progress** — **2/2 engine tasks complete** (T334–T335). **P0**

- [x] **T334** *(DONE)* T333. Compare per-layer module signatures and representative assignments with the full official model on dense, routed and hybrid stacks. Identify a changed late layer with unchanged global counts. — Both builds matched both graph modes to 2,770 positions across 69 full models. Late axis swaps, reordering and folding faults failed. See [T334](calibration/verification.md#t334-results).
- [x] **T335** *(DONE)* T334. Exercise order and folding mutations across both batches. Report observed, independently verified and unknown layer semantics separately from config declarations. — Both builds checked 2,770 positions, verified 1,169 labels and retained 1,601 unknowns. Eight reports corrected 250 labels. See [T335](calibration/verification.md#t335-results).

## P108 — Measure cache growth and fixed state

**Progress** — **2/2 engine tasks complete** (T336–T337). **P0**

- [x] **T336** *(DONE)* T335. Reconcile standard KV and MLA cache slopes at multiple offsets with independent references. Check per-layer bytes, dtype and token boundaries. — Both builds matched GQA and MLA at offsets 1, 5 and 13. Both cache interfaces rejected 14 malformed transitions. See [T336](calibration/verification.md#t336-results).
- [x] **T337** *(DONE)* T336. Check hybrid and recurrent fixed states, sliding windows and cache replacement at relevant boundaries. Reject shifted lengths and incorrect state ownership. — Six corrected captures passed independent full-depth cache checks. Both builds rejected 207 changes and passed 1,107 tests with 19 reviewed warnings. See [T337](calibration/verification.md#t337-results).

## P109 — Deepen verification for the six remaining releases

**Progress** — **3/3 engine tasks complete** (T338–T340). **P1**

- [x] **T338** *(DONE)* T337. Recheck DeepSeek-V4.1-Flash parent and kernel interfaces and Phi-3.5-MoE LongRoPE equivalence against pinned first-party sources. Preserve strict failure reasons. — All 15 kernel call signatures bound. Both builds rejected the original classes and reproduced the Phi long-context disagreement through 131,072. See [T338](calibration/verification.md#t338-results).
- [x] **T339** *(DONE)* T338. Test DeepSeek-OCR and Unlimited-SVG vision configuration, prompt alignment and primary parent identity independently on both builds. — Both pins retained their primary class and 2,710 matched inventory entries. Two builds rejected misaligned local inputs and preserved the original strict blockers. See [T339](calibration/verification.md#t339-results).
- [x] **T340** *(DONE)* T339. Recheck xLSTM-7b kernel requirements and OpenELM-270M class resolution. Record the original two-mode strict results and separate author-code controls for all six. — All 24 original mode and build combinations stopped before a strict export. Both native control inventories matched. See [T340](calibration/verification.md#t340-results).

## P110 — Extend measured operator arithmetic

**Progress** — **2/2 engine tasks complete** (T341–T342). **P1**

- [x] **T341** *(DONE)* T340. Verify Conv1d bias additions on module and ATen traces with independent CPU cases. Preserve matrix work, reject ambiguous grouped or fused paths and replay all 179 traces. — All 175 matching Conv1d nodes across 179 paths added 71,771,392 bias additions on each build. Recorded matrix work stayed unchanged. See [T341](calibration/verification.md#t341-results).
- [x] **T342** *(DONE)* T341. Re-rank the remaining gaps and verify the largest defensible arithmetic or comparison class. Separate data-dependent operations and retain partial coverage. — Both audits separated 48 weight updates and measured 122,880,000 additional Whisper comparisons. 769 arithmetic gaps remain. See [T342](calibration/verification.md#t342-results).

## P111 — Validate multimodal parents at multiple input sizes

**Progress** — **2/2 engine tasks complete** (T343–T344). **P1**

- [x] **T343** *(DONE)* T342. Verify a pinned generative parent across two input sizes. Reconcile encoder, projector, inserted tokens and decoder geometry with independent references. — Full Qwen2.5-VL-72B meta inference matched 16, 32 and 64 image positions and 327,680 extra K/V bytes per token on both builds. See [T343](calibration/verification.md#t343-results).
- [x] **T344** *(DONE)* T343. Test shared parameters, task heads, missing components and changed interfaces. Preserve partial evidence and distinguish parent from child checks. — Both builds checked tied and untied task heads, partial evidence and four invalid parent interfaces. See [T344](calibration/verification.md#t344-results).

## P112 — Qualify verification depth

**Progress** — **1/1 engine tasks complete** (T345). **P0**

- [x] **T345** *(DONE)* T330–T344. Run CI and both offline builds against P104. Check strict cohorts, paired evidence, mutations, graph arithmetic, drift, exclusions and reader compatibility. Document results and remaining unknowns. — Both environments passed 1,130 tests and four extra generation checks. Strict coverage stayed at 69/75. The 101 reports, 179 paths and remaining gaps are documented in [T345](calibration/verification.md#t345-results).

## P113 — Correct parameter attribution

**Progress** — **2/2 engine tasks complete** (T346–T347). **P0**

Follow the [P113–P122 design](calibration/verification.md#p113p122-parameter-accuracy-and-independent-evidence).
For each change demonstrate the failure first, then check the clean case,
a targeted mutation and missing evidence on both Transformers builds.

- [x] **T346** *(DONE)* T345. Correct RWKV FFN and pre-normalization attribution. Independently count attention, FFN and norms in all 12 blocks. Preserve unique totals, head, cache and unrelated model results. — Both builds recovered 63,719,424 FFN and 1,536 pre-normalization elements. [T346](calibration/verification.md#t346-results).
- [x] **T347** *(DONE)* T346. Trace the four LFM2 ShortConv inventories and Zamba projections to their owning modules. Reclassify only proven roles. Preserve ambiguous weights in `other` and test unrelated convolution and linear layers. — Reclassified 881,141,760 mixer parameters across four pins. Zamba bridges stay separate. [T347](calibration/verification.md#t347-results).

## P114 — Verify all nine parameter categories

**Progress** — **2/2 engine tasks complete** (T348–T349). **P0**

- [x] **T348** *(DONE)* T347. Compare the nine categories with the full official meta inventory independently of the exporter. Cover shared and untied heads, Phi-1.5 bias, normalization, buffers and residual ownership. Report unverifiable categories explicitly. — All 621 category values per build matched, including the Phi-1.5 output bias. [T348](calibration/verification.md#t348-results).
- [x] **T349** *(DONE)* T348. Reproduce the DeepSeek-V3 million-parameter FFN-to-attention transfer in both graph modes and reject it after export. Retain the router control and test equal-total transfers, omissions and alias changes across dense, MoE and hybrid models. — Both changed categories were identified after native export on each build. [T349](calibration/verification.md#t349-results).

## P115 — Verify attention semantics and logical layers

**Progress** — **3/3 engine tasks complete** (T350–T352). **P0**

- [x] **T350** *(DONE)* T349. Check Qwen2, Qwen3, Qwen3 MoE and Llama attention using full modules and small official mask controls. Challenge enabled, disabled and absent windows. Score the 946 candidate labels only where supported. — Verified all 946 candidates with module and mask controls, reaching 2,115/2,770. [T350](calibration/verification.md#t350-results).
- [x] **T351** *(DONE)* T350. Check the 209 DeepSeek V2/V3 candidate labels against actual attention behavior. Reject a sliding label at position 60 in DeepSeek-V3. Keep V3.2 indexed attention and dense-to-MoE transitions distinct. — Verified 209 additional labels and rejected the layer-60 substitution. [T351](calibration/verification.md#t351-results).
- [x] **T352** *(DONE)* T351. Bind each exported stack, index, label and representative to both source graphs. Reject a report-only late substitution and mismatched modes. Repeat label mutation and removal across 2,770 positions and publish remaining unknowns by family. — All 13,850 report edits detected per build. Semantics verified for 2,324 positions, unknown for 446. [T352](calibration/verification.md#t352-results).

## P116 — Check attention geometry and boundaries

**Progress** — **2/2 engine tasks complete** (T353–T354). **P0**

- [x] **T353** *(DONE)* T352. Check GQA and MLA projection axes, low ranks, rotary and non-rotary widths, Q/K normalization, bias and compressed cache against official modules. Detect shape-preserving head regrouping and wrong K/V ownership. — Checked 54 graphs from 27 pins and detected 46 K/V swaps plus eight MLA split changes per build. [T353](calibration/verification.md#t353-results).
- [x] **T354** *(DONE)* T353. Compare rotary positions and mask reachability at window and scaling boundaries in prefill and cached decode. Include adjacent offsets, short reuse and a disabled control. Keep declared limits separate from observed behavior. — Checked dynamic RoPE, sliding masks, cached positions and short reuse. [T354](calibration/verification.md#t354-results).

## P117 — Verify routing and active parameters

**Progress** — **2/2 engine tasks complete** (T355–T356). **P0**

- [x] **T355** *(DONE)* T354. Compare DeepSeek grouped routing and Qwen top-k routing with small official CPU controls. Check group capacity, selected IDs, normalization, scaling and shared branches. Alter scores and policies without changing parameter counts. — Both modes for nine pins matched, including ten graphs with shared experts. [T355](calibration/verification.md#t355-results).
- [x] **T356** *(DONE)* T355. Reconcile dense, shared, routed and router work per layer with unique active parameters including and excluding embeddings. Test repeated versus distinct experts across tokens, moved dense layers and tied heads. — Verified 477 routed and eight dense positions across nine pins, detecting 34 schedule changes per build. [T356](calibration/verification.md#t356-results).

## P118 — Expand paired checkpoint coverage

**Progress** — **2/2 engine tasks complete** (T357–T358). **P1**

- [x] **T357** *(DONE)* T349. Pair a dense release from the original 69 with a revision-matched header archive and both captures. Reconcile aliases, omitted tied weights, head storage and dtype. Reject swapped revisions and missing shards. — Paired Qwen2.5-3B with both captures and reconciled 435 names to 434 BF16 tensors. [T357](calibration/verification.md#t357-results).
- [x] **T358** *(DONE)* T353, T357. Pair an MLA release and verify compressed projections, auxiliary scales and any extra prediction layers separately. Re-run the Qwen3 and Bamba controls. Report exact paired, partial and unavailable counts without changing native observations. — Four of 69 captures have paired inventories. Two have complete direct layouts and two require expert conversion. [T358](calibration/verification.md#t358-results).

## P119 — Cross-check six unresolved releases

**Progress** — **7/7 engine tasks complete** (T359–T365). **P0**

Use the [pinned implementation sources and test conditions](calibration/verification.md#p119-sources-for-the-six-unresolved-releases).
This work can begin from T345 independently of additional header acquisition.
Keep source inspection, local controls and native execution separate.
Do not add serving frameworks to the core or execute remote model code.

- [x] **T359** *(DONE)* T345. Verify OpenELM-270M against MLX-LM and llama.cpp. Reconcile all 16 variable-width layers, QKV packing, Q/K norms, shared output and cache growth with the Apple pin. Test source drift, late head changes and duplicate storage. — All 16 layers and both cache conventions checked against pinned source and CPU controls. External execution remains unknown. [T359](calibration/verification.md#t359-results).
- [x] **T360** *(DONE)* T359. Compare DeepSeek-V4.1-Flash with vLLM, SGLang, MLX-LM and MLX-VLM. Trace the parent class rewrite, nested config precedence, KV and index sources, Engram, visual insertion and DSpark capture boundaries. Flag substituted sources and unexecuted kernels. — Compared four implementation paths and verified the pre-block taps. MLX-LM rejects the release's Engram settings. [T360](calibration/verification.md#t360-results).
- [x] **T361** *(DONE)* T359. Compare Phi-3.5-MoE-instruct SparseMixer and LongRoPE with vLLM, SGLang and MLX-LM. Test lengths 4,096, 4,097, 4,098 and 131,072, cached steps and mixed batches. Retain per-runtime disagreements and the original class spelling. — Compared three source paths, including SGLang's row zero at length 4,097 and mixed-position behavior. [T361](calibration/verification.md#t361-results).
- [x] **T362** *(DONE)* T359. Cross-check DeepSeek-OCR with author code, vLLM, SGLang and MLX-VLM. Verify fusion, crop order, row markers, separator and insertion on global and tiled prompts. Reject OCR2 and same-size reordered views. — Verified 273 and 483 slots against four related paths. Corrected a missed view swap on four local graphs. [T362](calibration/verification.md#t362-results).
- [x] **T363** *(DONE)* T362. Audit Baidu's Unlimited-SVG recipe against its exact vLLM registry and processor. Separate patched 2,048-pixel preprocessing, 1,057 visual positions and primary class resolution. Reject OCR fallback as proof of SVG identity. — Confirmed 1,057 visual slots and rejected changed image sizes. vLLM 0.33.0 only matches the secondary OCR candidate. [T363](calibration/verification.md#t363-results).
- [x] **T364** *(DONE)* T359. Verify xLSTM-7b chunk, sequence and step dispatch from NX-AI and mlstm_kernels. Check state updates around chunk size 64. Evaluate xLSTM-metal only for matching recurrence semantics. Record Triton execution independently. — Observed native dispatch and verified a padded CPU control against an independent recurrence. Triton and Metal execution remain unknown. [T364](calibration/verification.md#t364-results).
- [x] **T365** *(DONE)* T359–T364. Publish a per-claim comparison for all six pins with references, shared code ancestry, conflicts and gaps. Repeat original prefill and decode on each build. Require original class, configuration and runtime evidence for any promotion. Document how to assess the next new architecture. — Rechecked 54 source references and 24 original trace requests. No strict promotions. [T365](calibration/verification.md#t365-results).

## P120 — Verify generative component boundaries

**Progress** — **2/2 engine tasks complete** (T366–T367). **P1**

- [x] **T366** *(DONE)* T352, T362. Follow a Qwen2.5-Omni Thinker input from encoder through projection, insertion, decoder and cache at two sizes. Check shared parameters and missing child evidence. Retain the Qwen2.5-VL control. — Verified 16 and 32 image positions, decoder entry and 57,344 KV bytes per additional token. [T366](calibration/verification.md#t366-results).
- [x] **T367** *(DONE)* T366. Verify one pinned FLUX producer-to-transformer connection at two latent sizes. Reject an equal-width conditioning swap and an absent producer. Keep Wan and Stable Audio controls and report unobserved pipeline stages. — Checked both encoder outputs at the transformer projections for eight and 16 packed latent tokens. [T367](calibration/verification.md#t367-results).

## P121 — Reduce arithmetic gaps

**Progress** — **2/2 engine tasks complete** (T368–T369). **P1**

- [x] **T368** *(DONE)* T345. Re-rank the 769 arithmetic and four bias gaps on the saved paths. Verify square and in-place additions with independent CPU references, alias and dtype controls. Exclude weight updates and double counting. — Closed 33 arithmetic gaps, adding 19,178,816 scalar operations per build with unchanged matrix work. [T368](calibration/verification.md#t368-results).
- [x] **T369** *(DONE)* T368. Test both Softplus threshold branches and preserve unknown branch counts without values. Replay all 179 paths. Report scalar, matrix and comparison deltas separately and retain partial coverage where needed. — Verified 34,728,064 additional comparisons. All 327 branch counts stay unknown. [T369](calibration/verification.md#t369-results).

## P122 — Qualify generative verification against P112

**Progress** — **1/1 engine tasks complete** (T370). **P0**

- [x] **T370** *(DONE)* T346–T369. Repeat [P112 qualification](calibration/verification.md#t345-results) on both builds. Check CI, readers, schemas, drift, warnings, 101 reports, 179 paths, field and layer mutations, paired coverage, all 75 public candidates and the gated exclusion. Explain changes and publish remaining unknowns separately from cross-runtime controls. — Both builds passed 69/75 public pins. Reconciled 101 reports and 179 paths, with 2,324 of 2,770 labels verified independently. [T370](calibration/verification.md#t370-results).

## P123 — Verify the remaining decoder masks

**Progress** — **2/2 engine tasks complete** (T371–T372). **P0**

- [x] **T371** *(DONE)* T370. Check the 324 fixed causal positions against eight official implementations. Reject unused sliding schedules and test Falcon with and without ALiBi. — Both builds verified 2,648 of 2,770 labels and detected every corresponding edit. [T371](calibration/verification.md#t371-results).
- [x] **T372** *(DONE)* T371. Check the remaining 122 positions for Dots1, Qwen2 MoE and SmolLM3. Verify mixed schedules, invalid windows and rotary representatives independently. — Verified all 2,770 original labels on both builds and retained distinct rotary groups. [T372](calibration/verification.md#t372-results).

## P124 — Expand projection checks

**Progress** — **1/1 engine tasks complete** (T373). **P0**

- [x] **T373** *(DONE)* T372. Check additional separate Q/K/V layouts from full modules to both SDPA graphs. Reject wrong head groups, normalization axes, bias and equal-shape substitutions. — Both builds checked 48 pins and rejected 220 projection and path edits. [T373](calibration/verification.md#t373-results).

## P125 — Qualify the decoder checks

**Progress** — **1/1 engine tasks complete** (T374). **P0**

- [x] **T374** *(DONE)* T373. Repeat both public batches and the offline suites on the two builds. Compare against P122 and publish layer and projection mutation coverage separately. — Both builds retained 69/75 strict passes, with 101 unchanged reports and all 179 paths reconciled. [T374](calibration/verification.md#t374-results).

## P126 — Restore indexed MLA history

**Progress** — **2/2 engine tasks complete** (T375–T376). **P0**

- [x] **T375** *(DONE)* T374. Restore DeepSeek-V3.2 indexer state and validate the cache slope against native prefill and decode in Python and Rust. — Both builds restored 14 candidates and 85,888 BF16 bytes per token across 61 layers. [T375](calibration/verification.md#t375-results).
- [x] **T376** *(DONE)* T375. Verify indexed MLA projections and the top-k mask path in both modes, including missing or misrouted evidence. — Verified both indexer implementations and caught the scatter position bypass. [T376](calibration/verification.md#t376-results).

## P127 — Verify contiguous QKV projections

**Progress** — **1/1 engine tasks complete** (T377). **P0**

- [x] **T377** *(DONE)* T376. Verify Phi-3 packed offsets, Q/K rotation, cache ownership and output projections. Reject equal-width slice swaps. — Verified three GQA releases and rejected K/V interval swaps on all six paths per build. [T377](calibration/verification.md#t377-results).

## P128 — Verify grouped QKV projections

**Progress** — **1/1 engine tasks complete** (T378). **P0**

- [x] **T378** *(DONE)* T377. Verify Falcon grouped QKV selection, matrix products and cache origins. Test alternative layouts separately. — Checked both Falcon-40B paths and kept alternate layouts unscored. [T378](calibration/verification.md#t378-results).

## P129 — Qualify the new attention checks

**Progress** — **1/1 engine tasks complete** (T379). **P0**

- [x] **T379** *(DONE)* T375–T378. Repeat P125 qualification, reconcile indexed cache and graph deltas and retest old and current readers. — Reconciled 101 reports and 179 paths with 53 geometry scores, 254 rejected geometry edits and unchanged strict counts. [T379](calibration/verification.md#t379-results).

## P130 — Verify indexed cache reports

**Progress** — **1/1 engine tasks complete** (T380). **P0**

- [x] **T380** *(DONE)* T379. Compare V3.2 decode cache claims against the original config and per-representative tensors. Reject stale reports in strict verification and preserve structural readability. — Rejected the P125 report and accepted all 69 current two-mode pins in both builds. [T380](calibration/verification.md#t380-results).

## P131 — Check hybrid attention schedules

**Progress** — **2/2 engine tasks complete** (T381–T382). **P0**

- [x] **T381** *(DONE)* T380. Reject incompatible active hybrid head groups before folding and preserve inactive schedules. — Both builds rejected all ten invalid active ratios and preserved six inactive controls. [T381](calibration/verification.md#t381-results).
- [x] **T382** *(DONE)* T381. Bind attention projections and paths to active LFM2, LFM2 MoE, Bamba, Granite MoE Hybrid and Nemotron H blocks. — Verified 41 attention positions across eight hybrid releases in both modes. [T382](calibration/verification.md#t382-results).

## P132 — Verify gated queries

**Progress** — **1/1 engine tasks complete** (T383). **P0**

- [x] **T383** *(DONE)* T382. Verify Qwen3 Next query and output gate ports and normalized per-head widths. — Both builds verified 12 Qwen3 Next full-attention blocks and rejected gate and normalization edits. [T383](calibration/verification.md#t383-results).

## P133 — Verify shared attention calls

**Progress** — **1/1 engine tasks complete** (T384). **P0**

- [x] **T384** *(DONE)* T383. Verify Zamba input concatenation, shared QKV and output ownership and per-call history. — Verified 13 Zamba calls per mode against four shared projections and separate caches. [T384](calibration/verification.md#t384-results).

## P134 — Qualify hybrid attention

**Progress** — **1/1 engine tasks complete** (T385). **P0**

- [x] **T385** *(DONE)* T381–T384. Replay both public cohorts, compare against P129, mutate active representatives and run offline regression gates. — Both builds checked 2,174 SDPA positions across 63 releases and rejected 466 geometry edits. All 101 reports matched P129. [T385](calibration/verification.md#t385-results).

## P135 — Correct recurrent decode

**Progress** — **1/1 engine tasks complete** (T386). **P0**

- [x] **T386** *(DONE)* T385. Fix the cached Mamba and Falcon Mamba mask. Require one position, history-independent matrix work and stable state layouts in folded and full traces. — Both families now produce one position at either history length in both builds. [T386](calibration/verification.md#t386-results).

## P136 — Check causal output evidence

**Progress** — **1/1 engine tasks complete** (T387). **P0**

- [x] **T387** *(DONE)* T386. Bind the main text output to the actual step, batch, output width and floating type in the graph and strict report. Reject stale and incomplete evidence. — Replaying P134 rejected exactly five stale decode reports and 640 isolated edits per build. [T387](calibration/verification.md#t387-results).

## P137 — Replay consecutive generation steps

**Progress** — **1/1 engine tasks complete** (T388). **P0**

- [x] **T388** *(DONE)* T387. Compare repeated wrapper steps, logits and every returned state with official CPU forwards. Include a wrong-history control and input immutability. — Both builds matched three successive steps for Mamba, Falcon Mamba and Qwen2. [T388](calibration/verification.md#t388-results).

## P138 — Qualify corrected decode

**Progress** — **1/1 engine tasks complete** (T389). **P0**

- [x] **T389** *(DONE)* T388. Replay P134 on both builds. Reconcile all changed reports, operator counts, strict checks and reader compatibility. Reject the five stale reports. — Each build matched five full-model counters at two batch sizes. Exactly five of 101 reports changed and 69/75 public pins passed. [T389](calibration/verification.md#t389-results).

## P139 — Trace selective state updates

**Progress** — **1/1 engine tasks complete** (T390). **P0**

- [x] **T390** *(DONE)* T389. Bind Mamba and Falcon Mamba history, current token, convolution and selective update to their returned states. Mutate a source, an update and an owner. — Both builds checked five representatives covering 272 positions, rejected 35 rewires and detected ten missing outputs. [T390](calibration/verification.md#t390-results).

## P140 — Verify grouped recurrent paths

**Progress** — **1/1 engine tasks complete** (T391). **P0**

- [x] **T391** *(DONE)* T390. Check Bamba, Granite MoE Hybrid and Nemotron H grouped state widths, schedule and updates against full modules. Preserve MLP-only controls. — Both builds checked 128 grouped positions on four releases and excluded 25 MLP positions. All 32 edits and eight omissions were detected per build. [T391](calibration/verification.md#t391-results).

## P141 — Verify Gated DeltaNet

**Progress** — **1/1 engine tasks complete** (T392). **P0**

- [x] **T392** *(DONE)* T391. Check Qwen3 Next decay, gating and recurrent matrix axes and owners. Reject same-shape substitutions. — Both builds verified 36 Qwen3 Next positions, rejected 16 edits and detected three omissions. Three tiny CPU steps matched native generation. [T392](calibration/verification.md#t392-results).

## P142 — Verify short convolutions

**Progress** — **1/1 engine tasks complete** (T393). **P0**

- [x] **T393** *(DONE)* T392. Check LFM2 and LFM2 MoE convolution histories, gating and current-token output, including folded ownership and an inactive block. — Both builds checked five convolution representatives covering 60 positions across four releases. Each rejected 42 edits and detected five omissions. [T393](calibration/verification.md#t393-results).

## P143 — Separate shared and per-layer state

**Progress** — **1/1 engine tasks complete** (T394). **P0**

- [x] **T394** *(DONE)* T393. Check RWKV shifts and accumulators and Zamba recurrent calls with shared attention. Reject swaps, stale state and unintended aliasing. Replay all 16 releases. — Both builds matched 237 slots on 103 representatives for 584 logical layers across 16 releases. RWKV and Zamba rejected 272 edits and detected 68 omissions per build. [T394](calibration/verification.md#t394-results).

## P144 — Expand paired checkpoints

**Progress** — **1/1 engine tasks complete** (T395). **P1**

- [x] **T395** *(DONE)* T394. Add digest-pinned metadata from additional architectures where available. Check unique names, shapes, dtype and storage totals against the framework. — Both builds verified 1,450 BF16 tensors across nine new shards. Seven of 69 public passes now have paired inventories. [T395](calibration/verification.md#t395-results).

## P145 — Resolve comparable fields

**Progress** — **1/1 engine tasks complete** (T396). **P1**

- [x] **T396** *(DONE)* T395. Reaudit the 599 unscored fields. Check provable defaults and derivations against independent sources, with missing, inactive and changed controls. — Both builds matched 53 additional fields and detected all 53 changes and 53 omissions. Combined matches reached 1,116 of 1,666 with four inactive. [T396](calibration/verification.md#t396-results).

## P146 — Verify active and stored parameters

**Progress** — **1/1 engine tasks complete** (T397). **P1**

- [x] **T397** *(DONE)* T396. Cross-check routed and shared expert counts, tied objects and mixed precision layouts. Separate logical activity, unique parameters and physical storage. — Both builds checked 138 graphs, 834 routed banks and 136 aliases, separating seven mixed native layouts from seven paired storage inventories. [T397](calibration/verification.md#t397-results).

## P147 — Replay new decoder implementations

**Progress** — **1/1 engine tasks complete** (T398). **P1**

- [x] **T398** *(DONE)* T397. Compare executable DeepSeek-V4.1-Flash and OpenELM paths with pinned author references, including compressed history, taps and rotary placement. — Both builds checked both compressed stores and pre-block taps and rejected 24 OpenELM path edits apiece. [T398](calibration/verification.md#t398-results).

## P148 — Reconcile routing and kernels

**Progress** — **1/1 engine tasks complete** (T399). **P1**

- [x] **T399** *(DONE)* T398. Replay Phi-3.5-MoE routing and rotation and xLSTM-7b state transitions against executable references. Identify backend differences. — Both builds verified both expert implementations and seven xLSTM path edits. Phi attention diverged at lengths 4,097 and 4,098. [T399](calibration/verification.md#t399-results).

## P149 — Check visual parent inputs

**Progress** — **1/1 engine tasks complete** (T400). **P1**

- [x] **T400** *(DONE)* T399. Check DeepSeek-OCR and Unlimited-SVG processor output, crop order, visual token insertion and parent boundaries. Retry all six original releases. — Both builds checked eight synthetic prompts and four graph pairs. All 24 original attempts reproduced their earlier failures. [T400](calibration/verification.md#t400-results).

## P150 — Reconcile operator gaps

**Progress** — **1/1 engine tasks complete** (T401). **P2**

- [x] **T401** *(DONE)* T400. Rank remaining arithmetic and bias sites on corrected graphs. Count only work with independent formulas and preserve data-dependent unknowns. — Arithmetic gaps fell from 736 to 336 and bias gaps from four to zero. All 101 evidence exports stayed identical on each build. [T401](calibration/verification.md#t401-results).

## P151 — Review diagnostics

**Progress** — **1/1 engine tasks complete** (T402). **P2**

- [x] **T402** *(DONE)* T401. Resolve reproducible Pyright diagnostics and classify remaining test warnings by cause. Reject new warnings without blanket suppression. — Both full Pyright runs are clean. Classified all 19 warnings and bounded repeats without filters. [T402](calibration/verification.md#t402-results).

## P152 — Requalify both installations

**Progress** — **1/1 engine tasks complete** (T403). **P2**

- [x] **T403** *(DONE)* T402. Reconcile both public cohorts, paired artifacts, compute gaps, six unresolved releases, Python and Rust tests, old readers and all remaining exclusions. — Both builds passed 1,380 tests plus six generation checks each. Strict passes remain 69/75 with seven paired inventories and one gated exclusion. [T403](calibration/verification.md#t403-results).

## P153 — Check the OpenELM decoder path

**Progress** — **1/1 engine tasks complete** (T404). **P0**

- [x] **T404** *(DONE)* T403. Verify the local OpenELM path from input through normalization, masking, attention, residuals and gated projections to the shared head. Reject altered edges in both modes. — Both builds rejected 56 full and folded path edits and passed 128 tests each. [T404](calibration/verification.md#t404-results).

## P154 — Verify single-file storage

**Progress** — **1/1 engine tasks complete** (T405). **P1**

- [x] **T405** *(DONE)* T404. Pair single-file release headers with original configs and full official meta inventories. Test corrupted pins, missing evidence, aliases and storage totals. — Matched 14 single-file inventories and retained one dtype mismatch. Both builds passed 192 tests each. [T405](calibration/verification.md#t405-results).

## P155 — Reconcile paired releases

**Progress** — **1/1 engine tasks complete** (T406). **P1**

- [x] **T406** *(DONE)* T405. Reconcile paired archives against both original graph modes and T403 captures. Check previous results, reader compatibility, coverage and exclusions on both builds. — Both builds matched 21/69 inventories with one dtype mismatch and 47 unpaired. Each passed 495 tests and both readers accepted 23 reports. [T406](calibration/verification.md#t406-results).

## P156 — Audit remaining release indexes

**Progress** — **1/1 engine tasks complete** (T407). **P0**

- [x] **T407** *(DONE)* T406. Probe the 47 unpaired public revisions for indexed storage. Pin complete, independently reproducible inventories and replay both modes. Keep partial metadata separate. — All 47 checked. Both builds matched 32 more inventories, reaching 53/69 with one conflict and 15 unpaired. Each passed 546 tests and both readers accepted 55 reports. [T407](calibration/verification.md#t407-results).

## P157 — Diagnose the SmolLM storage conflict

**Progress** — **1/1 engine tasks complete** (T408). **P0**

- [x] **T408** *(DONE)* T407. Check the SmolLM-135M dtype declaration, framework parameters and stored tensor layout independently. Test the discrepancy and its strict verdict. — Both builds isolated 272 BF16 versus FP32 discrepancies totaling 538,060,032 stored bytes. The strict failure remains. Each passed 552 tests. [T408](calibration/verification.md#t408-results).

## P158 — Recheck missing scalar comparisons

**Progress** — **1/1 engine tasks complete** (T409). **P0**

- [x] **T409** *(DONE)* T408. Classify all 546 outstanding positions. Add independent field evidence where applicable and reject changes and omissions. — Both builds verified 235 more inactive expert fields across 47 full stacks, leaving 311 positions unscored. Each passed 559 tests. [T409](calibration/verification.md#t409-results).

## P159 — Review the six unresolved releases

**Progress** — **1/1 engine tasks complete** (T410). **P0**

- [x] **T410** *(DONE)* T409. Check original execution and alternative implementation evidence for all six. Cover new architecture behavior without promoting substitute paths. — Reproduced all 24 original blockers and verified 54 source pins. Each build rejected 96 attention edits across four local graph pairs and passed 339 tests. [T410](calibration/verification.md#t410-results).

## P160 — Cross-check parameter scopes

**Progress** — **1/1 engine tasks complete** (T411). **P1**

- [x] **T411** *(DONE)* T410. Reconcile expert routing, hybrid layers and multimodal parent totals against independent inventories. Check sharing and partial layouts. — Recounted 17 releases from archived shapes and checked both local image parents. All 54 archive outcomes were unchanged. Each build passed 190 tests. [T411](calibration/verification.md#t411-results).

## P161 — Audit remaining arithmetic sites

**Progress** — **1/1 engine tasks complete** (T412). **P1**

- [x] **T412** *(DONE)* T411. Recount the 336 open sites. Verify any additional work with independent formulas and keep data-dependent totals partial. — Replayed 179 paths and recovered 179,200 explicit comparisons. Left 327 Softplus and five scatter sites open. Both builds passed 312 tests. [T412](calibration/verification.md#t412-results).

## P162 — Expand generation reference cases

**Progress** — **1/1 engine tasks complete** (T413). **P1**

- [x] **T413** *(DONE)* T412. Check additional pinned image, video and audio generator configurations and real component boundaries against official implementations. — Three more pinned denoisers matched full meta execution. All rejected wrong widths, wiring and missing entries. Both builds passed 63 tests. [T413](calibration/verification.md#t413-results).

## P163 — Requalify evidence and compatibility

**Progress** — **1/1 engine tasks complete** (T414). **P2**

- [x] **T414** *(DONE)* T413. Run both installations, original cohorts, storage and field audits, Python and Rust suites and legacy readers. Reconcile all changes and exclusions. — Each build passed 1,495 Python and nine generation tests with 19 reviewed warnings. Both readers validated 156 reports. The strict score remains 69/75. [T414](calibration/verification.md#t414-results).

## P164 — Verify Qwen1.5 MoE and OLMoE

**Progress** — **1/1 engine tasks complete** (T415). **P0**

- [x] **T415** *(DONE)* T414. Reconcile both routed stacks with fixed release headers and full models. Verify the correct width, shared gates, top-k counts and last expert. — Both builds matched 7,392 expert matrices across 40 layers in both modes and passed 377 tests. [T415](calibration/verification.md#t415-results).

## P165 — Separate LFM2 routing buffers

**Progress** — **1/1 engine tasks complete** (T416). **P0**

- [x] **T416** *(DONE)* T415. Verify the dense prefix and the routed suffix in LFM2-8B-A1B. Reconcile persistent biases separately from parameters and embedding aliases. — Both builds verified 2,112 matrices and 2,816 persistent buffer bytes separately in both modes. Each passed 416 tests. [T416](calibration/verification.md#t416-results).

## P166 — Check Granite hybrid release names

**Progress** — **1/1 engine tasks complete** (T417). **P0**

- [x] **T417** *(DONE)* T416. Verify Granite 4.0 H Tiny's original packed projections and router names against both stacks. Reject ambiguous or incorrect mappings and verify active counts. — Both builds matched all 587 logical names to 586 stored tensors, checked 6-of-64 routing and passed 567 tests. [T417](calibration/verification.md#t417-results).

## P167 — Replay the expanded MoE cohort

**Progress** — **1/1 engine tasks complete** (T418). **P1**

- [x] **T418** *(DONE)* T417. Repeat offline tests, archive comparisons and reader checks on both installations. Compare against the T414 captures and report residual gaps. — Each installation passed 1,503 tests and nine generation checks. Both readers validated 160 reports per build. Archive matches rose to 57/69 and strict coverage stayed at 69/75. [T418](calibration/verification.md#t418-results).

## P168 — Verify Mixtral expert storage

**Progress** — **1/1 engine tasks complete** (T419). **P0**

- [x] **T419** *(DONE)* T418. Audit both Mixtral releases against their original shard headers, check all routed matrices and recount active parameters. — Both builds verified 2,112 expert matrices in 88 layers across both modes. Each passed 610 tests. [T419](calibration/verification.md#t419-results).

## P169 — Verify Granite 3.0 MoE sharing

**Progress** — **1/1 engine tasks complete** (T420). **P0**

- [x] **T420** *(DONE)* T419. Verify the original Granite 3.0 expert banks and separate a tied parameter from both FP32 storage entries. — Both modes matched 219/219 names and 1,334,625,280 unique parameters. Both builds passed 613 tests. [T420](calibration/verification.md#t420-results).

## P170 — Replay the three additional releases

**Progress** — **1/1 engine tasks complete** (T421). **P1**

- [x] **T421** *(DONE)* T420. Compare both installations against T418, reconcile all new archives and validate reader compatibility. — Each build passed 1,512 tests and nine generation checks. Readers validated 163 reports per build. Archives reached 60/69 and strict coverage stayed at 69/75. [T421](calibration/verification.md#t421-results).

## P171 — Verify Zamba shared storage

**Progress** — **1/1 engine tasks complete** (T422). **P0**

- [x] **T422** *(DONE)* T421. Verify Zamba's shared calls, private bridges and A_log storage against the pinned release and recount unique and active parameters. — Both builds matched 893 names to 784 tensors, verified 7,232,490,496 unique parameters and passed 18 focused tests. [T422](calibration/verification.md#t422-results).

## P172 — Verify the separate Dots1 release

**Progress** — **1/1 engine tasks complete** (T423). **P0**

- [x] **T423** *(DONE)* T422. Verify the independently pinned dots-studio expert banks, routers and correction buffers without changing the original rednote-hilab result. — Both builds checked 23,424 routed matrices, 61 correction buffers and 142,774,373,888 unique parameters in a separate release. Each passed 42 focused tests. [T423](calibration/verification.md#t423-results).

## P173 — Replay Zamba and Dots1 evidence

**Progress** — **1/1 engine tasks complete** (T424). **P1**

- [x] **T424** *(DONE)* T423. Compare offline results and both readers with T421, keeping the additional release distinct from the public cohort. — Both builds passed 1,515 tests and nine generation checks. Both readers validated 165 reports per build. Archives reached 61/69 and original strict passes stayed at 69/75. [T424](calibration/verification.md#t424-results).

## P174 — Verify Qwen3 Next predictor storage

**Progress** — **1/1 engine tasks complete** (T425). **P0**

- [x] **T425** *(DONE)* T424. Verify the complete single-block MTP inventory independently and separate its storage from the Qwen3 Next text model. — Both builds verified 1,553 predictor tensors and kept 1,650,471,424 additional elements outside text parameters. Each passed 256 verifier tests. [T425](calibration/verification.md#t425-results).

## P175 — Verify Qwen3 Next hybrid expert storage

**Progress** — **1/1 engine tasks complete** (T426). **P0**

- [x] **T426** *(DONE)* T425. Bind the 41 pinned headers to both graphs, verify hybrid expert layouts and recount decoder roles and active parameters. — Both builds matched all 75,944 tensors and checked 73,728 decoder expert matrices in both modes. Each passed 69 focused tests. [T426](calibration/verification.md#t426-results).

## P176 — Replay Qwen3 Next release evidence

**Progress** — **1/1 engine tasks complete** (T427). **P1**

- [x] **T427** *(DONE)* T426. Recalculate storage independently and compare both offline builds and readers with T424. — Each build passed 1,518 tests and nine generation checks. Both readers validated 166 reports per build. Matched inventories reached 62/69 and original strict passes stayed at 69/75. [T427](calibration/verification.md#t427-results).

## P177 — Check pinned index sizes

**Progress** — **1/1 engine tasks complete** (T428). **P0**

- [x] **T428** *(DONE)* T427. Reject contradictory pinned index byte totals without losing tensor-level diagnostics. — Both builds passed 299 tests. A one-byte index discrepancy blocks a match and retains the physical count. [T428](calibration/verification.md#t428-results).

## P178 — Verify DeepSeek FP8 releases

**Progress** — **1/1 engine tasks complete** (T429). **P0**

- [x] **T429** *(DONE)* T428. Verify V3, R1 and V3.2 decoder and predictor storage, scales, buffers and expert layouts against both graph modes. — Both builds reconciled all 489 headers and 44,544 decoder expert matrices per release. Three index conflicts stay outside matches. [T429](calibration/verification.md#t429-results).

## P179 — Replay DeepSeek release evidence

**Progress** — **1/1 engine tasks complete** (T430). **P1**

- [x] **T430** *(DONE)* T429. Recount release storage independently and compare both builds and both readers with T427. — Each build passed 1,523 tests and nine generation checks. Both readers validated 169 reports per build. Archives reached 66/69 with 62 matches and four discrepancies. [T430](calibration/verification.md#t430-results).

## P180 — Verify indexed token selection

**Progress** — **1/1 engine tasks complete** (T431). **P0**

- [x] **T431** *(DONE)* T430. Bind DeepSeek-V3.2 causal selection and padded rank lookup to the physical SDPA mask in both implementations. — Both builds rejected 23 independent edits and matched the 61-layer model in both modes. [T431](calibration/verification.md#t431-results).

## P181 — Verify key compaction

**Progress** — **1/1 engine tasks complete** (T432). **P0**

- [x] **T432** *(DONE)* T431. Check binary mask compaction paths and report conditional scatter additions separately from known work. — Both builds passed 464 tests and isolated 90,752 conditional additions across five sites. [T432](calibration/verification.md#t432-results).

## P182 — Replay indexed masks and work

**Progress** — **1/1 engine tasks complete** (T433). **P1**

- [x] **T433** *(DONE)* T432. Compare independent CPU masks and replay both builds and readers against T430. — Each build checked 16,640 masks, passed 1,532 tests and nine generation checks and preserved all 69/75 original passes. [T433](calibration/verification.md#t433-results).

## P183 — Verify indexed attention scores

**Progress** — **1/1 engine tasks complete** (T434). **P0**

- [x] **T434** *(DONE)* T433. Check the score and selector paths against both official DeepSeek-V3.2 implementations. — Both builds rejected 12 scoring edits per mode and passed 22 focused tests. [T434](calibration/verification.md#t434-results).

## P184 — Verify indexed cache writes

**Progress** — **1/1 engine tasks complete** (T435). **P0**

- [x] **T435** *(DONE)* T434. Bind compacted keys, cache slots, past states and returned states to the same layer. — Both builds rejected 27 write edits and verified all 16,384 binary histories. [T435](calibration/verification.md#t435-results).

## P185 — Recompute sparse attention scores

**Progress** — **1/1 engine tasks complete** (T436). **P0**

- [x] **T436** *(DONE)* T435. Check CPU scores and token choices with independent signed examples. — Both official CPU paths matched scalar scores and ranks, including a rank-preserving scale control. [T436](calibration/verification.md#t436-results).

## P186 — Audit related attention paths

**Progress** — **1/1 engine tasks complete** (T437). **P0**

- [x] **T437** *(DONE)* T436. Probe grouped Qwen4, MLA and hybrid paths with isolated edits and close demonstrated gaps. — Each build passed 473 tests and checked ten Qwen4 indexed layers and two CPU budgets. [T437](calibration/verification.md#t437-results).

## P187 — Reconcile remaining configuration fields

**Progress** — **1/1 engine tasks complete** (T438). **P1**

- [x] **T438** *(DONE)* T437. Classify the 311 outstanding positions and extend independently supported checks. — Both builds verified 35 more inactive fields, leaving 276 of 1,666 positions unscored. [T438](calibration/verification.md#t438-results).

## P188 — Expand independent parameter recounts

**Progress** — **1/1 engine tasks complete** (T439). **P1**

- [x] **T439** *(DONE)* T438. Check additional storage-backed role and activation totals. — Both builds recounted 65/69 releases and rejected all 216 new isolated changes. [T439](calibration/verification.md#t439-results).

## P189 — Reassess the six unresolved releases

**Progress** — **1/1 engine tasks complete** (T440). **P1**

- [x] **T440** *(DONE)* T439. Replay original failures and review independent implementation evidence. — All 24 original failures reproduced. Checked 61 source references and the MLX-VLM boundary. [T440](calibration/verification.md#t440-results).

## P190 — Bound conditional Softplus work

**Progress** — **1/1 engine tasks complete** (T441). **P1**

- [x] **T441** *(DONE)* T440. Check data-dependent operator ranges and preserve unconditional totals. — Both builds reproduced bounds for 327 Softplus sites on 24 paths. Branch counts remain unknown. [T441](calibration/verification.md#t441-results).

## P191 — Verify generative component boundaries

**Progress** — **1/1 engine tasks complete** (T442). **P1**

- [x] **T442** *(DONE)* T441. Check cross-component projection, sharing or activity with controlled edits. — Both builds rejected swapped Qwen2-Audio ports and no longer matched null counts. 381 tests passed per build. [T442](calibration/verification.md#t442-results).

## P192 — Qualify the architecture checks

**Progress** — **1/1 engine tasks complete** (T443). **P1**

- [x] **T443** *(DONE)* T442. Replay both builds and readers against T433 and reconcile coverage changes. — Both builds passed 1,548 tests plus nine generation checks. 69/75 strict passes, 169 documents per reader and unchanged warnings. [T443](calibration/verification.md#t443-results).

## P193 — Verify fixed speech encoders

**Progress** — **1/1 engine tasks complete** (T444). **P0**

- [x] **T444** *(DONE)* T443. Check Qwen2-Audio and Whisper input and output geometry against official encoders. — Both builds rejected 12 edits and matched both odd-length meta encoders. [T444](calibration/verification.md#t444-results).

## P194 — Verify Whisper decoder ports

**Progress** — **1/1 engine tasks complete** (T445). **P0**

- [x] **T445** *(DONE)* T444. Check Whisper decoder tokens, encoder states and logits in prefill and decode. — Both builds accepted the two original paths and rejected 14 edits across prefill and decode. [T445](calibration/verification.md#t445-results).

## P195 — Verify Whisper cache storage

**Progress** — **1/1 engine tasks complete** (T446). **P0**

- [x] **T446** *(DONE)* T445. Bind self and cross cache ports to decoder layers and independently recount storage. — Both builds matched official caches and rejected all seven native-valid edits on each of two layouts. [T446](calibration/verification.md#t446-results).

## P196 — Qualify speech evidence

**Progress** — **1/1 engine tasks complete** (T447). **P1**

- [x] **T447** *(DONE)* T446. Replay strict speech mutations, both installations and existing readers. — Each build passed 1,555 tests and nine generation checks, rejected 29 edits and retained 69/75 strict public passes. [T447](calibration/verification.md#t447-results).

## P197 — Verify causal prefill

**Progress** — **1/1 engine tasks complete** (T448). **P0**

- [x] **T448** *(DONE)* T447. Check prompt tokens, masks and full-sequence logits against the causal text wrapper and selected vocabulary. — Both builds rejected 48 prompt edits and passed 282 verifier tests. [T448](calibration/verification.md#t448-results).

## P198 — Verify causal decode context

**Progress** — **1/1 engine tasks complete** (T449). **P0**

- [x] **T449** *(DONE)* T448. Check decode mask and position geometry against history and the single-token step, preserving RWKV. — Both builds matched 481 ports across 69 public reports and rejected all eight decode edits. [T449](calibration/verification.md#t449-results).

## P199 — Qualify causal text evidence

**Progress** — **1/1 engine tasks complete** (T450). **P1**

- [x] **T450** *(DONE)* T449. Replay native-valid changes and compare both environments, public reports and readers with T447. — Both builds passed 1,575 tests and nine generation checks, isolated 962 public edits and retained 69/75 strict passes. [T450](calibration/verification.md#t450-results).

## P200 — Verify standard cache ports

**Progress** — **1/1 engine tasks complete** (T451). **P0**

- [x] **T451** *(DONE)* T450. Check MHA, MQA and GQA cache roles, order, shapes, owners and dtype during strict decode replay. — Both builds passed 304 verifier tests and isolated 336 port edits on 48 standard reports. [T451](calibration/verification.md#t451-results).

## P201 — Recount standard cache storage

**Progress** — **1/1 engine tasks complete** (T452). **P0**

- [x] **T452** *(DONE)* T451. Reconcile ordered per-layer growth with per-sequence totals and fixed bytes. — Both installations rejected all 384 native-valid edits and retained the 48 original passes. [T452](calibration/verification.md#t452-results).

## P202 — Verify sliding histories

**Progress** — **1/1 engine tasks complete** (T453). **P0**

- [x] **T453** *(DONE)* T452. Compare mixed and uniform physical windows, logical history and saturation boundaries with official caches. — Both builds passed 315 verifier tests and matched native Mistral and mixed Qwen3 histories. [T453](calibration/verification.md#t453-results).

## P203 — Reconcile nonstandard decode states

**Progress** — **1/1 engine tasks complete** (T454). **P0**

- [x] **T454** *(DONE)* T453. Audit and verify compressed MLA, hybrid and recurrent state layouts and storage against native controls. — Both builds matched 871 newly checked layers and rejected 84 edits including the four V3.2 controls. [T454](calibration/verification.md#t454-results).

## P204 — Qualify cache replay

**Progress** — **1/1 engine tasks complete** (T455). **P0**

- [x] **T455** *(DONE)* T454. Retain native-valid mutations and repeat both builds, public cohorts, archive and reader checks against T450. — Both installations passed 1,605 tests plus nine generation checks, isolated 468 edits and retained 69/75 strict public passes. [T455](calibration/verification.md#t455-results).

## P205 — Extend independent field checks

**Progress** — **1/1 engine tasks complete** (T456). **P1**

- [x] **T456** *(DONE)* T455. Audit the 276 unscored positions with positive structural evidence and mutation controls. — Both builds added 65 matches across 2,572 layers, leaving 211 of 1,666 positions unscored. [T456](calibration/verification.md#t456-results).

## P206 — Revisit release storage evidence

**Progress** — **1/1 engine tasks complete** (T457). **P1**

- [x] **T457** *(DONE)* T456. Check missing header pairs, FP8 index conflicts and the dtype mismatch against revision-bound metadata. — Rechecked all seven exceptions. Three index totals equal two bytes per stored element and still conflict. Both builds retain 62 inventory matches. [T457](calibration/verification.md#t457-results).

## P207 — Check Qwen4 decode

**Progress** — **1/1 engine tasks complete** (T458). **P1**

- [x] **T458** *(DONE)* T457. Exercise grouped attention and PLE state across a native single-token step and an exported decode. — Restored both grouped states. Both builds matched full-depth Qwen4 at three group boundaries and rejected 328 edits each. [T458](calibration/verification.md#t458-results).

## P208 — Recheck six blocked releases

**Progress** — **1/1 engine tasks complete** (T459). **P1**

- [x] **T459** *(DONE)* T458. Review pinned architecture and model sources and replay both modes without release overrides. — Both builds reproduced all 12 failures per installation by snapshot and repository. All 61 source references matched. [T459](calibration/verification.md#t459-results).

## P209 — Bound conditional arithmetic

**Progress** — **1/1 engine tasks complete** (T460). **P2**

- [x] **T460** *(DONE)* T459. Reassess Softplus and floating scatter gaps, retaining conditional counts and rerunning the census. — Both builds retained 332 conditional gaps on 179 paths. Checked 28,672 masks and the separate Qwen4 decode graphs. [T460](calibration/verification.md#t460-results).

## P210 — Verify native xLSTM inventory

**Progress** — **1/1 engine tasks complete** (T461). **P0**

- [x] **T461** *(DONE)* T460. Bind folded control metadata, weight owners, roles and tensor sizes to the full meta model. — Both builds rejected 23 edits per mode and passed 38 native tests. [T461](calibration/verification.md#t461-results).

## P211 — Check native xLSTM recurrence

**Progress** — **1/1 engine tasks complete** (T462). **P0**

- [x] **T462** *(DONE)* T461. Verify each prefill and decode update, gating, readout and final state writes from operand edges. — Each build passed 40 tests and rejected all 629 individual operator substitutions. [T462](calibration/verification.md#t462-results).

## P212 — Check Qwen2.5 multimodal text towers

**Progress** — **1/1 engine tasks complete** (T463). **P1**

- [x] **T463** *(DONE)* T462. Verify the VL and Omni thinker text schedules and dense projections on independent official backbones. — Both builds checked 108 layers, two schedules and ten inactive expert fields. [T463](calibration/verification.md#t463-results).

## P213 — Extend decoder field checks

**Progress** — **1/1 engine tasks complete** (T464). **P1**

- [x] **T464** *(DONE)* T463. Check GPT-2 and OPT dense layers and complete the causal schedules supported by explicit block selectors. — Both builds verified seven schedules over 186 layers and twenty inactive fields. [T464](calibration/verification.md#t464-results).

## P214 — Verify encoder and decoder evidence

**Progress** — **1/1 engine tasks complete** (T465). **P1**

- [x] **T465** *(DONE)* T464. Separate BART and T5 towers, including their feed-forward inventory, causal roles and relative bias. — Both builds checked four schedules and twenty inactive fields across 24 layers. [T465](calibration/verification.md#t465-results).

## P215 — Qualify generative field coverage

**Progress** — **1/1 engine tasks complete** (T466). **P1**

- [x] **T466** *(DONE)* T465. Replay both field scorecards, the six blocked controls, warning gates and public batches. — Both builds passed 1,627 tests. Across 1,666 positions, 1,194 matched, 324 were inactive and 148 remain unscored. Strict public passes stayed at 69/75. [T466](calibration/verification.md#t466-results).

## P216 — Verify Mamba mixer ownership

**Progress** — **1/1 engine tasks complete** (T467). **P0**

- [x] **T467** *(DONE)* T466. Check every Mamba and Falcon-Mamba layer and substantiate inactive attention and expert fields with the SSM inventory. — Both builds checked 296 layers and 54 inactive fields, including the explicit Falcon-Mamba width. [T467](calibration/verification.md#t467-results).

## P217 — Verify RWKV time and channel mixing

**Progress** — **1/1 engine tasks complete** (T468). **P0**

- [x] **T468** *(DONE)* T467. Separate recurrent and feed-forward ownership in RWKV and check the nine inactive fields. — Both builds checked 12 original blocks and nine inactive fields with unchanged prior results. [T468](calibration/verification.md#t468-results).

## P218 — Check shared Zamba feed-forward ownership

**Progress** — **1/1 engine tasks complete** (T469). **P1**

- [x] **T469** *(DONE)* T468. Check shared FFN weights at every hybrid position and verify inactive expert fields without multiplying shared weights. — Both builds verified nine shared weights across 13 hybrid positions and five inactive fields. [T469](calibration/verification.md#t469-results).

## P219 — Qualify recurrent field checks

**Progress** — **1/1 engine tasks complete** (T470). **P1**

- [x] **T470** *(DONE)* T469. Replay both scorecards and mutation controls, compare to T466 and run both warning and static gates. — Both builds retained 1,194 matches, verified 392 inactive positions and left 80 unscored. Strict passes stayed at 69/75. [T470](calibration/verification.md#t470-results).

## P220 — Bind xLSTM operand roles

**Progress** — **1/1 engine tasks complete** (T471). **P0**

- [x] **T471** *(DONE)* T470. Separate activation edges, constants and parameters and reject substituted state inputs. — Both builds rejected six edits per mode and passed 42 tests. [T471](calibration/verification.md#t471-results).

## P221 — Verify xLSTM intermediate tensors

**Progress** — **1/1 engine tasks complete** (T472). **P0**

- [x] **T472** *(DONE)* T471. Derive expected shapes and dtypes independently of reported consumer metadata for both native modes. — Both builds rejected 1,258 coordinated edits each across 629 operations. [T472](calibration/verification.md#t472-results).

## P222 — Audit shared graph operand checks

**Progress** — **1/1 engine tasks complete** (T473). **P0**

- [x] **T473** *(DONE)* T472. Challenge shared path checks on adjacent architectures with incorrect roles, ports and tensor metadata. — Both builds rejected 750 edits, preserved 179 paths and passed 247 tests. [T473](calibration/verification.md#t473-results).

## P223 — Verify Mamba prefill recurrence

**Progress** — **1/1 engine tasks complete** (T474). **P0**

- [x] **T474** *(DONE)* T473. Follow each explicit Mamba and Falcon-Mamba prefill update, ordered read and gate. — Both builds verified six prefill graphs and rejected 192 index changes and 255 live operator changes. [T474](calibration/verification.md#t474-results).

## P224 — Check recurrent state continuity

**Progress** — **1/1 engine tasks complete** (T475). **P0**

- [x] **T475** *(DONE)* T474. Compare the prefill state handed to decode with an independent continuation, including convolution history. — Both builds checked 272 public layers, 24 CPU transitions and 96 wrong-owner controls. [T475](calibration/verification.md#t475-results).

## P225 — Verify effective FFN widths

**Progress** — **1/1 engine tasks complete** (T476). **P1**

- [x] **T476** *(DONE)* T475. Compare undocumented FFN widths to the original projections and independent framework defaults. — Both builds verified five widths across 156 layers and confirmed 40 sparse Qwen4 blocks. Field coverage reached 1,592/1,666. [T476](calibration/verification.md#t476-results).

## P226 — Verify activations and normalization

**Progress** — **1/1 engine tasks complete** (T477). **P1**

- [x] **T477** *(DONE)* T476. Check effective activation functions and norm epsilon values against framework behavior. — Both builds checked 214 FFN activations and 200 normalization sites. Coverage reached 1,607/1,666. [T477](calibration/verification.md#t477-results).

## P227 — Distinguish position mechanisms

**Progress** — **1/1 engine tasks complete** (T478). **P1**

- [x] **T478** *(DONE)* T477. Verify rotary, ALiBi, learned absolute and relative bias paths and their layer selectors. — Both builds checked 286 selectors and 114 layer labels. Coverage reached 1,629/1,666. [T478](calibration/verification.md#t478-results).

## P228 — Verify hybrid expert fields

**Progress** — **1/1 engine tasks complete** (T479). **P1**

- [x] **T479** *(DONE)* T478. Reconcile GraniteMoEHybrid and Nemotron-H routed, dense and shared inventories. — Both builds rejected 568 layer edits across three pins and verified eight synthetic routed pairs. Coverage reached 1,634/1,666. [T479](calibration/verification.md#t479-results).

## P229 — Deepen DeepSeek V4.1 verification

**Progress** — **1/1 engine tasks complete** (T480). **P1**

- [x] **T480** *(DONE)* T479. Test Engram, compressed attention and DSpark boundaries with independent pinned evidence. — Both builds checked 768 Engram addresses, first candidate eviction and three draft windows. Fixed batched DSpark rotation. Original parent remains unmapped. [T480](calibration/verification.md#t480-results).

## P230 — Check three decoder controls

**Progress** — **1/1 engine tasks complete** (T481). **P1**

- [x] **T481** *(DONE)* T480. Exercise PhiMoE cache boundaries, OpenELM layer layouts and xLSTM chunk boundaries. — Checked all 32 PhiMoE caches, rejected 178 OpenELM split edits and verified six xLSTM lengths per build. Both builds passed 586 tests. [T481](calibration/verification.md#t481-results).

## P231 — Verify OCR and SVG parent behavior

**Progress** — **1/1 engine tasks complete** (T482). **P1**

- [x] **T482** *(DONE)* T481. Check processor-specific tiling, fusion and token placement for DeepSeek-OCR and Unlimited-SVG. — Both builds passed 81 tests and six additional tiled graph pairs. Verified feature packing and concrete placeholders without promoting either original parent. [T482](calibration/verification.md#t482-results).

## P232 — Check variable visual token counts

**Progress** — **1/1 engine tasks complete** (T483). **P1**

- [x] **T483** *(DONE)* T482. Vary grid dimensions and padding and verify merged positions, text injection and cache length. — Both builds passed 435 verifier tests. Checked variable grids and left padding through image injection and one cached step on both Qwen parents. [T483](calibration/verification.md#t483-results).

## P233 — Extend Omni generation checks

**Progress** — **1/1 engine tasks complete** (T484). **P1**

- [x] **T484** *(DONE)* T483. Verify audio lengths, Thinker to Talker interfaces and supported speech generation stages. — Both builds passed 787 tests and nine native audio exports. Verified forced Thinker and Talker steps and Token2Wav up to the BigVGAN output convolution. [T484](calibration/verification.md#t484-results).

## P234 — Audit conditional costs and storage

**Progress** — **1/1 engine tasks complete** (T485). **P2**

- [x] **T485** *(DONE)* T484. Reconcile conditional arithmetic, activated elements, aliases and physical archive differences. — Both builds passed 374 cases and rejected all 332 injected totals. Reproduced all 66 paired inventories and three unpaired cases. [T485](calibration/verification.md#t485-results).

## P235 — Qualify generative verification

**Progress** — **1/1 engine tasks complete** (T486). **P0**

- [x] **T486** *(DONE)* T485. Replay both environments, old and new mutation controls, warnings, static gates and public cohorts. — Both builds passed 1,810 tests with the same 19 warnings. Reproduced all 101 reports and 1,634/1,666 covered positions. Strict passes remain 69/75. [T486](calibration/verification.md#t486-results).

## P236 — Verify SDPA scales

**Progress** — **1/1 engine tasks complete** (T487). **P0**

- [x] **T487** *(DONE)* T486. Check explicit SDPA scale against every represented attention layer, including custom scales. — Both builds passed 169 tests and rejected 166 negative and 166 missing scales on the original 126 graphs. [T487](calibration/verification.md#t487-results).

## P237 — Verify attention inference arguments

**Progress** — **1/1 engine tasks complete** (T488). **P0**

- [x] **T488** *(DONE)* T487. Check dropout, causal mode, mask binding and grouped attention arguments. — Both builds passed 171 tests and rejected 498 inference argument edits plus all T487 controls. [T488](calibration/verification.md#t488-results).

## P238 — Verify residual arithmetic

**Progress** — **1/1 engine tasks complete** (T489). **P0**

- [x] **T489** *(DONE)* T488. Require the intended addition coefficients and live operands on both residual paths. — Both builds passed 53 tests and rejected all 228 altered joins while accepting 76 explicit unit coefficients. [T489](calibration/verification.md#t489-results).

## P239 — Verify dense normalization and FFNs

**Progress** — **1/1 engine tasks complete** (T490). **P0**

- [x] **T490** *(DONE)* T489. Check normalization epsilon and axes, activation and gated product order. — Both builds passed 55 tests and rejected 420 individual edits on 38 dense graphs. [T490](calibration/verification.md#t490-results).

## P240 — Gate dense decoder paths

**Progress** — **1/1 engine tasks complete** (T491). **P0**

- [x] **T491** *(DONE)* T490. Require residual and SwiGLU evidence for both modes of the 19 dense Qwen and Llama pins. — Both builds passed 664 tests, verified 1,799 norm sites and 694 gates, and reproduced 69 public reports. [T491](calibration/verification.md#t491-results).

## P241 — Verify Mixtral and OLMoE routing

**Progress** — **1/1 engine tasks complete** (T492). **P0**

- [x] **T492** *(DONE)* T491. Check top-k, scoring and normalization for both Mixtral releases and OLMoE. — Both builds passed 59 tests and checked 12 routed releases, including 104 additional layers. [T492](calibration/verification.md#t492-results).

## P242 — Verify Qwen3-Next routing

**Progress** — **1/1 engine tasks complete** (T493). **P0**

- [x] **T493** *(DONE)* T492. Check expert weighting, shared gate and residual aggregation. — Both builds passed 61 tests, checked 48 Qwen3-Next layers and rejected 58 edits on the two gated releases. [T493](calibration/verification.md#t493-results).

## P243 — Verify DeepSeek V3.2 routing

**Progress** — **1/1 engine tasks complete** (T494). **P0**

- [x] **T494** *(DONE)* T493. Verify group selection, correction bias and uncorrected expert weights. — Both builds passed 237 tests, verified 14 router pairs and rejected 72 grouped selection edits. [T494](calibration/verification.md#t494-results).

## P244 — Verify Granite routing

**Progress** — **1/1 engine tasks complete** (T495). **P0**

- [x] **T495** *(DONE)* T494. Check Granite MoE and hybrid routing, shared FFNs and per-layer ownership. — Both routed Granite releases add 64 layers, with Micro excluded. [T495](calibration/verification.md#t495-results).

## P245 — Verify LFM2 and Dots1 routing

**Progress** — **1/1 engine tasks complete** (T496). **P0**

- [x] **T496** *(DONE)* T495. Verify family-specific scoring, expert layouts and aggregation. — Both public pairs match, adding 83 routed layers and six CPU controls. [T496](calibration/verification.md#t496-results).

## P246 — Reconcile active expert parameters

**Progress** — **1/1 engine tasks complete** (T497). **P0**

- [x] **T497** *(DONE)* T496. Check all 18 routed releases and distinguish token activity from observed batch visits. — All 18 releases match across 834 routed banks. Batch visits require observed IDs. [T497](calibration/verification.md#t497-results).

## P247 — Integrate DeepSeek V4.1 evidence

**Progress** — **1/1 engine tasks complete** (T498). **P1**

- [x] **T498** *(DONE)* T497. Check backbone boundaries with Engram, compressed attention and DSpark evidence. — Both modes bind all 40 cache rows, Engram history and ordered DSpark reads. The parent remains unmapped. [T498](calibration/verification.md#t498-results).

## P248 — Reconcile PhiMoE boundaries

**Progress** — **1/1 engine tasks complete** (T499). **P1**

- [x] **T499** *(DONE)* T498. Check primary class, LongRoPE selection and frequency conflicts. — Both original mappings and FP32 tables are checked. The long rotation conflict remains. [T499](calibration/verification.md#t499-results).

## P249 — Reconcile OpenELM parent mapping

**Progress** — **1/1 engine tasks complete** (T500). **P1**

- [x] **T500** *(DONE)* T499. Compare the original parent and per-layer layout with the official implementation. — Per-class mapping diagnostics, exact FP32 frequencies and 228 rejected rotation edits per build. The parent remains unmapped. [T500](calibration/verification.md#t500-results).

## P250 — Reconcile xLSTM state transitions

**Progress** — **1/1 engine tasks complete** (T501). **P1**

- [x] **T501** *(DONE)* T500. Check native and original backend assumptions and state update equivalence. — All 32 backend configs are checked. Native and emulated padded continuations passed at release widths. Original Triton remains unverified. [T501](calibration/verification.md#t501-results).

## P251 — Reconcile DeepSeek OCR vision

**Progress** — **1/1 engine tasks complete** (T502). **P1**

- [x] **T502** *(DONE)* T501. Check original vision config and parent fusion evidence. — Verified each live SAM path with 106 rejected edits per build. Both original vision config failures remain. [T502](calibration/verification.md#t502-results).

## P252 — Reconcile Unlimited SVG generation

**Progress** — **1/1 engine tasks complete** (T503). **P1**

- [x] **T503** *(DONE)* T502. Check original vision stack, fusion and generation handoff. — All 24 CLIP layers and two decode transitions checked. Original strict coverage remains 69/75. [T503](calibration/verification.md#t503-results).

## P253 — Verify multi-image and video prompts

**Progress** — **1/1 engine tasks complete** (T504). **P1**

- [x] **T504** *(DONE)* T503. Check batches, variable grids, image ownership and video timing. — Three images and two videos reached the decoder. A longer time interval exposes a 5.26.0 position conflict. [T504](calibration/verification.md#t504-results).

## P254 — Verify joint Omni inputs

**Progress** — **1/1 engine tasks complete** (T505). **P1**

- [x] **T505** *(DONE)* T504. Check joint speech, text and vision inputs and consecutive generation steps. — Joint image, speech and text reached two forced continuations. Both builds rejected all 84 layer and step swaps. [T505](calibration/verification.md#t505-results).

## P255 — Verify diffusion pipeline boundaries

**Progress** — **1/1 engine tasks complete** (T506). **P1**

- [x] **T506** *(DONE)* T505. Follow text conditioning and denoising through scheduler and VAE interfaces. — Verified two FLUX updates, latent order and VAE outputs at two sizes with synthetic sigmas. [T506](calibration/verification.md#t506-results).

## P256 — Verify video generation geometry

**Progress** — **1/1 engine tasks complete** (T507). **P1**

- [x] **T507** *(DONE)* T506. Check temporal positions, frame compression and spatiotemporal attention. — Corrected frame rounding and checked 30 or 40 self-attention blocks plus VAE chunk geometry. [T507](calibration/verification.md#t507-results).

## P257 — Verify action generation steps

**Progress** — **1/1 engine tasks complete** (T508). **P1**

- [x] **T508** *(DONE)* T507. Check visual conditioning and consecutive action denoising steps. — Verified ten XVLA denoising steps, a masked camera and three CPU updates. [T508](calibration/verification.md#t508-results).

## P258 — Verify dense encoder inventories

**Progress** — **1/1 engine tasks complete** (T509). **P2**

- [x] **T509** *(DONE)* T508. Check the remaining 25 expert positions against five full text encoders. — Verified all 25 expert positions across 90 layers, leaving seven context limits unscored. [T509](calibration/verification.md#t509-results).

## P259 — Audit context limits

**Progress** — **1/1 engine tasks complete** (T510). **P2**

- [x] **T510** *(DONE)* T509. Investigate seven unscored limits and preserve unknowns without sufficient evidence. — Excluded four inert length aliases on three families and preserved all seven unknown limits. [T510](calibration/verification.md#t510-results).

## P260 — Reconcile storage exceptions

**Progress** — **1/1 engine tasks complete** (T511). **P2**

- [x] **T511** *(DONE)* T510. Recheck the seven conflicting or unavailable archive comparisons. — Both builds reproduced 62 matches, three index conflicts, one dtype mismatch and three revision-bound unavailability reasons. [T511](calibration/verification.md#t511-results).

## P261 — Verify conditional computation

**Progress** — **1/1 engine tasks complete** (T512). **P2**

- [x] **T512** *(DONE)* T511. Separate conditional FLOPs, dynamic expert work and measured totals. — Checked 179 paths, separating 37 routed matrix subsets from conditional work. Both builds rejected 862 edits each. [T512](calibration/verification.md#t512-results).

## P262 — Qualify generative operator checks

**Progress** — **1/1 engine tasks complete** (T513). **P0**

- [x] **T513** *(DONE)* T512. Repeat both offline suites, mutation checks, report replay and protocol compatibility. — Each build passed 1,927 default and 59 optional cases and reproduced 101 reports. Readers agreed. Strict public coverage remains 69/75. [T513](calibration/verification.md#t513-results).

## P263 — Verify split-half rotation

**Progress** — **1/1 engine tasks complete** (T514). **P0**

- [x] **T514** *(DONE)* T513. Bind both live Q/K rotations to the projected heads, slices, signs and trigonometric factors. — Both builds rejected all 176 rotary edits while retaining 44 clean graphs. [T514](calibration/verification.md#t514-results).

## P264 — Verify rotary frequencies and positions

**Progress** — **1/1 engine tasks complete** (T515). **P0**

- [x] **T515** *(DONE)* T514. Compare inverse frequencies, angle construction, position inputs and offsets with independent arithmetic. — Both builds checked 21 default and one Llama 3 pin and rejected all 176 phase and scaling edits. [T515](calibration/verification.md#t515-results).

## P265 — Require Mistral dense paths

**Progress** — **1/1 engine tasks complete** (T516). **P0**

- [x] **T516** *(DONE)* T515. Check both residuals, RMSNorm and SwiGLU on all three pinned Mistral releases. — Both modes now cover 22 releases, 806 gated layers and 2,026 norm sites. All 101 reports matched T513. [T516](calibration/verification.md#t516-results).

## P266 — Distinguish dense decoder variants

**Progress** — **1/1 engine tasks complete** (T517). **P0**

- [x] **T517** *(DONE)* T516. Check Granite, OLMo, Phi and StarCoder2 scaling, normalization and branch order. — Both builds verified ten additional releases and rejected 206 graph and 326 full-layer edits. [T517](calibration/verification.md#t517-results).

## P267 — Verify long-context transitions

**Progress** — **1/1 engine tasks complete** (T518). **P0**

- [x] **T518** *(DONE)* T517. Exercise YaRN, LongRoPE, dynamic scaling and sliding windows across their boundaries. — Both builds passed 18 boundary cases, eight wider controls and all 44 public captures. [T518](calibration/verification.md#t518-results).

## P268 — Verify chunked generation

**Progress** — **1/1 engine tasks complete** (T519). **P0**

- [x] **T519** *(DONE)* T518. Compare full and chunked prefill with multiple decode steps and retained state. — Both builds matched 12 cached steps and rejected 304 output edits across 58 public models. [T519](calibration/verification.md#t519-results).

## P269 — Verify Qwen3.5 hybrid generation

**Progress** — **1/1 engine tasks complete** (T520). **P1**

- [x] **T520** *(DONE)* T519. Check hybrid attention, recurrent state and visual fusion on the same path. — Both builds verified two original parents, their live image and cache paths, and rejected 64 layer edits. [T520](calibration/verification.md#t520-results).

## P270 — Verify Qwen4 hybrid generation

**Progress** — **1/1 engine tasks complete** (T521). **P1**

- [x] **T521** *(DONE)* T520. Bind compressed index selection, per-layer embeddings and expert work to their owners. — Both builds matched 40 expert layers, ten grouped selectors and one PLE in folded and full graphs. Each rejected 102 original-layer changes and five unfolded substitutions. [T521](calibration/verification.md#t521-results).

## P271 — Verify Gemma 3 multimodal generation

**Progress** — **1/1 engine tasks complete** (T522). **P1**

- [x] **T522** *(DONE)* T521. Check local and global attention and projected vision states in the original parent. — Both builds followed 256 image tokens through the original 62-layer dimension control. Each rejected 62 mask substitutions and four changed decode scales. [T522](calibration/verification.md#t522-results).

## P272 — Verify Llama 4 Scout fusion

**Progress** — **1/1 engine tasks complete** (T523). **P1**

- [x] **T523** *(DONE)* T522. Check multi-image ownership across fusion and routed layers. — Both builds traced two ordered images, 48 routed layers and one continuation. Each rejected 96 layer substitutions and distinguished Top-1 slots from 16-bank work. [T523](calibration/verification.md#t523-results).

## P273 — Verify Qwen3 Omni generation

**Progress** — **1/1 engine tasks complete** (T524). **P1**

- [x] **T524** *(DONE)* T523. Connect joint inputs to audio generation and check continuation state. — Both builds checked 3 forced frames, 45 predictor calls and 5,205 output samples. Native Talker audio positions remain blocked by the missing audio config. [T524](calibration/verification.md#t524-results).

## P274 — Verify multimodal positions

**Progress** — **1/1 engine tasks complete** (T525). **P1**

- [x] **T525** *(DONE)* T524. Check image ordering, video timestamps, unequal resolutions and batch boundaries. — Both builds followed three images and two videos through DeepStack, fractional timestamps and cached positions 20.5 and 16.5. [T525](calibration/verification.md#t525-results).

## P275 — Verify diffusion scheduling

**Progress** — **1/1 engine tasks complete** (T526). **P1**

- [x] **T526** *(DONE)* T525. Compare recorded scheduler settings, multiple updates and VAE handoff. — Both Wan pins matched the same UniPC configuration, three flow updates, orders 1/2/1 and 16-channel VAE handoff. FLUX release settings remain unknown. [T526](calibration/verification.md#t526-results).

## P276 — Recheck DeepSeek V4.1 Flash

**Progress** — **1/1 engine tasks complete** (T527). **P1**

- [x] **T527** *(DONE)* T526. Test Engram mapping, DSpark and original parent execution at the pinned revision. — Verified 129,280 raw IDs, 99,092 Engram keys, 217 split steps and all five greedy DSpark decisions. Neither build mapped the parent. [T527](calibration/verification.md#t527-results).

## P277 — Recheck Phi 3.5 MoE

**Progress** — **1/1 engine tasks complete** (T528). **P1**

- [x] **T528** *(DONE)* T527. Compare the original task class and behavior at positions 4096 and 4097. — Both 32-layer built-in runs rebuilt at 4,097 but still rotated with short factors. Live limits and buffers are checked. The original task remains unsupported. [T528](calibration/verification.md#t528-results).

## P278 — Recheck OpenELM

**Progress** — **1/1 engine tasks complete** (T529). **P1**

- [x] **T529** *(DONE)* T528. Check variable attention widths and original parent mapping for OpenELM-270M. — All 304 width edits and 57 removed V edges failed on both builds. The four local graphs are unchanged and the original parent still requires custom code. [T529](calibration/verification.md#t529-results).

## P279 — Recheck xLSTM

**Progress** — **1/1 engine tasks complete** (T530). **P1**

- [x] **T530** *(DONE)* T529. Test xLSTM-7b state against the original Triton backend where executable. — Verified 288 native writes and rejected 12 allocation errors per build. The original Triton selectors fail config validation and this host lacks CUDA. [T530](calibration/verification.md#t530-results).

## P280 — Recheck DeepSeek OCR

**Progress** — **1/1 engine tasks complete** (T531). **P1**

- [x] **T531** *(DONE)* T530. Bind the original vision configuration and processor to the pinned parent. — Bound both processor pins to SAM and image slots. OCR uses 273 positions. The original vision config still blocks both releases. [T531](calibration/verification.md#t531-results).

## P281 — Recheck Unlimited SVG

**Progress** — **1/1 engine tasks complete** (T532). **P1**

- [x] **T532** *(DONE)* T531. Check processor, vision and generation boundaries under the original task. — Verified the SVG example's 1,060 positions and two forced decode steps against the pinned tokenizer and local graph. Original task still blocked at config. [T532](calibration/verification.md#t532-results).

## P282 — Extend generative field verification

**Progress** — **1/1 engine tasks complete** (T533). **P2**

- [x] **T533** *(DONE)* T532. Measure rotary, normalization, cache and hybrid policy evidence independently. — Replayed 98 components and 69 caches per build. Rejected 100 previously missed or obscured edits and retained T513 scores. [T533](calibration/verification.md#t533-results).

## P283 — Reconcile auxiliary storage

**Progress** — **1/1 engine tasks complete** (T534). **P2**

- [x] **T534** *(DONE)* T533. Distinguish shared parameters, quantized storage and auxiliary prediction heads. — Verified additive bytes on 65 complete matches, including four stored aliases and four predictors. One dtype mismatch stays unknown. [T534](calibration/verification.md#t534-results).

## P284 — Verify dynamic expert work

**Progress** — **1/1 engine tasks complete** (T535). **P2**

- [x] **T535** *(DONE)* T534. Separate conditional FLOPs and observed expert activity from bounds. — Rejected 270 top-k edits. Verified visit and parameter bounds on 37 routed paths with conditional FLOPs separate. [T535](calibration/verification.md#t535-results).

## P285 — Qualify optional generation warnings

**Progress** — **1/1 engine tasks complete** (T536). **P2**

- [x] **T536** *(DONE)* T535. Automate optional checks and classify warnings by test and upstream cause. — Collected 2,088 default and 77 opt-in cases per installation. Pinned generation now emits zero warnings. The 19 default warnings retain per-test caps. [T536](calibration/verification.md#t536-results).

## P286 — Qualify rotary and generative verification

**Progress** — **1/1 engine tasks complete** (T537). **P0**

- [x] **T537** *(DONE)* T536. Compare both offline suites, reports, mutations and Python and Rust compatibility against T513. — Both builds passed 2,165 tests. Reproduced 101 reports and 69/75 strict passes. All 19 reviewed warnings matched T513. [T537](calibration/verification.md#t537-results).

## P287 — Replay attention mutations

**Progress** — **1/1 engine tasks complete** (T538). **P0**

- [x] **T538** *(DONE)* T537. Bind both T537 capture sets to raw configs and native reports. Measure same-shape axis and rotation edits by distinct release and by operation. — Both builds rejected 101/288 edits. The 187 misses across 47 of 56 tested releases retained identical evidence. [T538](calibration/verification.md#t538-results).

## P288 — Verify projection layouts

**Progress** — **1/1 engine tasks complete** (T539). **P0**

- [x] **T539** *(DONE)* T538. Check Q, K and V head views and token/head transposes from separate, packed and grouped projections on the live SDPA branches. — Rejected all 55 input transposes on both builds. All 138 original graphs retained their classifications. [T539](calibration/verification.md#t539-results).

## P289 — Verify KV expansion

**Progress** — **1/1 engine tasks complete** (T540). **P0**

- [x] **T540** *(DONE)* T539. Require GQA and MQA to preserve head order, group count and the unexpanded cache source. Include the MHA bypass. — Both builds rejected all 196 group-axis edits across prefill and decode. The 138 original captures still passed. [T540](calibration/verification.md#t540-results).

## P290 — Verify attention output layout

**Progress** — **1/1 engine tasks complete** (T541). **P0**

- [x] **T541** *(DONE)* T540. Bind SDPA output axes and head flattening to the output projection, including gated context. — Both builds rejected all 56 axis edits, including the Falcon3 output. All 138 originals passed. [T541](calibration/verification.md#t541-results).

## P291 — Verify full-width rotation

**Progress** — **1/1 engine tasks complete** (T542). **P0**

- [x] **T542** *(DONE)* T541. Check complementary slices, sign, products and sum on standard full-width Q and K paths beyond the original four dense families. — Both builds rejected 136/232 sign edits, up from 88. All 138 original captures passed. [T542](calibration/verification.md#t542-results).

## P292 — Verify partial rotation

**Progress** — **1/1 engine tasks complete** (T543). **P0**

- [x] **T543** *(DONE)* T542. Check Phi and Phi3 rotated prefixes, unchanged suffixes and width boundaries against official settings. — Both builds rejected all 16 Phi and Phi3 sign edits and retained all clean classifications. [T543](calibration/verification.md#t543-results).

## P293 — Verify mixed rotation

**Progress** — **1/1 engine tasks complete** (T544). **P0**

- [x] **T544** *(DONE)* T543. Check MoE and hybrid rotation per active layer, including partial and bypass paths. — Both builds rejected 224/232 sign edits. The remaining eight were on the DeepSeek V3.2 indexer. [T544](calibration/verification.md#t544-results).

## P294 — Verify MLA and indexer rotation

**Progress** — **1/1 engine tasks complete** (T545). **P0**

- [x] **T545** *(DONE)* T544. Check DeepSeek MLA and the V3.2 indexer independently, including which coordinates rotate and which stay unchanged. — Both builds rejected 232/232 sign changes, including eight indexer edits. All 138 clean captures passed. [T545](calibration/verification.md#t545-results).

## P295 — Qualify attention mutations

**Progress** — **1/1 engine tasks complete** (T546). **P0**

- [x] **T546** *(DONE)* T545. Rerun both strict cohorts and reject all 288 T538 controls per build while retaining clean reports and original exclusions. — Both environments rejected 288/288 baseline edits and reproduced 101 reports, 69/75 strict passes and the original exclusions. [T546](calibration/verification.md#t546-results).

## P296 — Verify rotary frequency policies

**Progress** — **1/1 engine tasks complete** (T547). **P1**

- [x] **T547** *(DONE)* T546. Compare frequency formulas and long-context transitions with independent values for the added rotary paths. — Both builds rejected 120/120 buffer edits. Phi-4-mini passed all six boundary traces and rejected all six wrong thresholds. [T547](calibration/verification.md#t547-results).

## P297 — Verify dense block arithmetic

**Progress** — **1/1 engine tasks complete** (T548). **P1**

- [x] **T548** *(DONE)* T547. Check residual coefficients, normalization order, FFN activations and projection roles on the remaining dense paths. — Both builds passed all 38 dense pairs and rejected 90/90 edits across six newly checked pins. [T548](calibration/verification.md#t548-results).

## P298 — Verify expert arithmetic

**Progress** — **1/1 engine tasks complete** (T549). **P1**

- [x] **T549** *(DONE)* T548. Trace selected experts through activation, down projection, combination and residual addition. — Both builds passed 18 routed pairs and rejected 672 edits and 1,134 missing edges each. [T549](calibration/verification.md#t549-results).

## P299 — Verify hybrid execution order

**Progress** — **1/1 engine tasks complete** (T550). **P1**

- [x] **T550** *(DONE)* T549. Check attention, state-space and convolution handoffs across mixed blocks and cache updates. — Both builds passed 20 public paths and 14 synthetic boundary cases and rejected 86/86 residual edits. [T550](calibration/verification.md#t550-results).

## P300 — Exercise asymmetric decode inputs

**Progress** — **1/1 engine tasks complete** (T551). **P1**

- [x] **T551** *(DONE)* T550. Compare unequal head, sequence and batch sizes, padding on both sides and batched decode against official execution. — Both builds matched eager and SDPA CPU results for MHA, GQA and MQA and rejected 315/315 public batch edits. [T551](calibration/verification.md#t551-results).

## P301 — Verify long state continuity

**Progress** — **1/1 engine tasks complete** (T552). **P1**

- [x] **T552** *(DONE)* T551. Compare chunked and incremental updates across sliding, mixed and persistent state boundaries. — Both builds passed 86 prefix comparisons and 60 wrapper steps through length 133 and rejected three invalid continuations. [T552](calibration/verification.md#t552-results).

## P302 — Verify visual token placement

**Progress** — **1/1 engine tasks complete** (T553). **P1**

- [x] **T553** *(DONE)* T552. Follow images and video across resolution, merge, frame order and positional boundaries into the language model. — Both builds rejected ten visual or decoder path changes and retained the time boundary discrepancy. [T553](calibration/verification.md#t553-results).

## P303 — Verify Omni generation continuity

**Progress** — **1/1 engine tasks complete** (T554). **P1**

- [x] **T554** *(DONE)* T553. Check modality transitions, audio chunk state and generation handoffs on runnable official paths. — Both builds checked 32 audio layers and 5,205 versus 4,650 waveform samples, rejecting seven edits. [T554](calibration/verification.md#t554-results).

## P304 — Verify diffusion guidance

**Progress** — **1/1 engine tasks complete** (T555). **P1**

- [x] **T555** *(DONE)* T554. Check conditional and unconditional branches and guidance through multiple scheduler updates and the decoder handoff. — Both Wan pins passed three guided updates with six transformer calls, rejecting nine path edits. [T555](calibration/verification.md#t555-results).

## P305 — Verify multi-token prediction

**Progress** — **1/1 engine tasks complete** (T556). **P1**

- [x] **T556** *(DONE)* T555. Separate stored heads, executed proposals and accepted tokens across multiple generation steps. — Four greedy CPU budgets matched in both builds, including different submission counts near the limit. [T556](calibration/verification.md#t556-results).

## P306 — Report verification depth

**Progress** — **1/1 engine tasks complete** (T557). **P2**

- [x] **T557** *(DONE)* T556. Count independent configuration, structure, arithmetic and executed path evidence with explicit denominators and unknowns. — Both builds loaded 70/75 configs and verified 2,770 labels across 69 pairs. Numerical inference remains unknown. [T557](calibration/verification.md#t557-results).

## P307 — Reassess unresolved releases

**Progress** — **1/1 engine tasks complete** (T558). **P2**

- [x] **T558** *(DONE)* T557. Recheck the six original blockers and archive discrepancies against new primary evidence, preserving unsupported states where necessary. — All six configs and three index digests matched. The changed SVG shard has an identical header. [T558](calibration/verification.md#t558-results).

## P308 — Qualify generative verification

**Progress** — **1/1 engine tasks complete** (T559). **P0**

- [x] **T559** *(DONE)* T558. Compare both offline suites, strict exports, new controls, warning attribution and Python, Rust and legacy readers against T537. — Each build passed 2,253 tests, matched 101 native documents and retained 19 reviewed warnings. [T559](calibration/verification.md#t559-results).

## P309 — Replay normalization mutations

**Progress** — **1/1 engine tasks complete** (T560). **P0**

- [x] **T560** *(DONE)* T559. Replay one final epsilon edit in each of 138 T559 graphs and identify missed changes by release and mode. — Both builds reproduced 62 misses across 31 pins and 76 dense rejections. [T560](calibration/verification.md#t560-results).

## P310 — Verify routed normalization

**Progress** — **1/1 engine tasks complete** (T561). **P0**

- [x] **T561** *(DONE)* T560. Bind Qwen MoE, Mixtral, Dots, Granite and OLMoE block, attention and final norms to official modules. — Both builds verified ten pairs and rejected 20 final and 72 internal edits. [T561](calibration/verification.md#t561-results).

## P311 — Verify MLA normalization

**Progress** — **1/1 engine tasks complete** (T562). **P0**

- [x] **T562** *(DONE)* T561. Check DeepSeek query and compressed KV normalization against their actual low-rank inputs and projections. — Both builds verified five more releases and rejected ten final and 80 internal edits. [T562](calibration/verification.md#t562-results).

## P312 — Verify recurrent normalization

**Progress** — **1/1 engine tasks complete** (T563). **P0**

- [x] **T563** *(DONE)* T562. Cover Mamba, RWKV, Zamba, LFM2, Bamba and mixed stacks, including repeated and gated sites. — Both builds rejected 62 final and 526 internal epsilon edits on 31 non-dense pairs. [T563](calibration/verification.md#t563-results).

## P313 — Verify normalization arithmetic

**Progress** — **1/1 engine tasks complete** (T564). **P0**

- [x] **T564** *(DONE)* T563. Check the live reduction, epsilon, inverse root, dtype conversions, learned scale and gate order. — Both builds passed 35 controls and retained all 588 non-dense scalar rejections. [T564](calibration/verification.md#t564-results).

## P314 — Verify output projections

**Progress** — **1/1 engine tasks complete** (T565). **P0**

- [x] **T565** *(DONE)* T564. Connect the final norm to logits through the expected head, tied weights, casts and scaling. — Both builds matched 28 tied and 41 independent heads and rejected all 138 head edits. [T565](calibration/verification.md#t565-results).

## P315 — Qualify normalization checks

**Progress** — **1/1 engine tasks complete** (T566). **P0**

- [x] **T566** *(DONE)* T565. Reject 138/138 final edits and replay internal controls and clean public pairs on both installations. — Both builds rejected 858/858 edits on both capture sets and matched all 101 native reports. [T566](calibration/verification.md#t566-results).

## P316 — Verify expert handoffs

**Progress** — **1/1 engine tasks complete** (T567). **P1**

- [x] **T567** *(DONE)* T566. Bind expert inputs, activated projections, weighted combination, shared branches and residuals across complete routed paths. — Both builds rejected all 98 port swaps and retained the T549 arithmetic and edge controls. [T567](calibration/verification.md#t567-results).

## P317 — Reconcile activated parameters

**Progress** — **1/1 engine tasks complete** (T568). **P1**

- [x] **T568** *(DONE)* T567. Separate theoretical bounds from actual expert visits for single tokens and batches with repeated selections. — Both builds reconciled 36 modes and rejected inconsistent work and invented visits. [T568](calibration/verification.md#t568-results).

## P318 — Verify LongRoPE transitions

**Progress** — **1/1 engine tasks complete** (T569). **P1**

- [x] **T569** *(DONE)* T568. Compare threshold crossings, prefix reuse and cache rebuilds against the official long-context path. — Both builds passed 65 controls and six original Phi3 modes and rejected both altered limits. [T569](calibration/verification.md#t569-results).

## P319 — Verify long generation state

**Progress** — **1/1 engine tasks complete** (T570). **P1**

- [x] **T570** *(DONE)* T569. Compare chunk boundaries, sliding windows and recurrent state continuation on longer sequences. — Both builds matched 160 native checkpoints, 120 explicit steps and all 15 fixed-state reports. [T570](calibration/verification.md#t570-results).

## P320 — Verify released predictor heads

**Progress** — **1/1 engine tasks complete** (T571). **P1**

- [x] **T571** *(DONE)* T570. Distinguish stored, executable and accepted DeepSeek and Qwen multi-token prediction paths. — Both builds verified two original and two diagnostic meta drafts. Release acceptance remains unknown. [T571](calibration/verification.md#t571-results).

## P321 — Verify visual preprocessing

**Progress** — **1/1 engine tasks complete** (T572). **P1**

- [x] **T572** *(DONE)* T571. Follow raw image and video controls through processors and visual tokens into the language model. — Both builds matched all 296 CPU patch rows, 74 merged tokens and both parent calls. [T572](calibration/verification.md#t572-results).

## P322 — Verify streamed Omni generation

**Progress** — **1/1 engine tasks complete** (T573). **P1**

- [x] **T573** *(DONE)* T572. Check audio chunk boundaries, multimodal positions and Talker continuation against official execution. — Both builds checked 12 frame lengths and a 3,000-frame replay. The native Talker gap remains. [T573](calibration/verification.md#t573-results).

## P323 — Verify video diffusion continuity

**Progress** — **1/1 engine tasks complete** (T574). **P1**

- [x] **T574** *(DONE)* T573. Bind multiple guided scheduler updates to the conditioning and decoded video sequence. — Both builds passed 58 Wan tests and checked five guided steps through nine returned frames. [T574](calibration/verification.md#t574-results).

## P324 — Compare DeepSeek V4.1 Flash execution

**Progress** — **1/1 engine tasks complete** (T575). **P1**

- [x] **T575** *(DONE)* T574. Compare publisher inference operators with local graphs and record unresolved original task differences. — Both builds passed 134 tests and retained nine identical exports each. The original parent remains unresolved. [T575](calibration/verification.md#t575-results).

## P325 — Resolve Phi MoE task evidence

**Progress** — **1/1 engine tasks complete** (T576). **P1**

- [x] **T576** *(DONE)* T575. Reconcile the original Phi-3.5-MoE task class and test LongRoPE above 4,096 tokens. — Both builds passed 168 tests. Actual rotations still use the short grid at 8,193 and the built-in head returns BF16. [T576](calibration/verification.md#t576-results).

## P326 — Compare xLSTM state updates

**Progress** — **1/1 engine tasks complete** (T577). **P1**

- [x] **T577** *(DONE)* T576. Check xLSTM-7b native kernel declarations and state transitions against reference execution. — Both builds passed 63 tests. All 32 native backends stayed below 2.93e−7 against FP64. Requested Triton remains unverified. [T577](calibration/verification.md#t577-results).

## P327 — Compare Apple OpenELM execution

**Progress** — **1/1 engine tasks complete** (T578). **P1**

- [x] **T578** *(DONE)* T577. Independently check the OpenELM-270M local implementation against the Apple release. — Both builds passed 105 tests and rejected 386/386 rank edits. All 16 cached blocks matched the synthetic FP64 control. [T578](calibration/verification.md#t578-results).

## P328 — Verify DeepSeek OCR parent

**Progress** — **1/1 engine tasks complete** (T579). **P1**

- [x] **T579** *(DONE)* T578. Check the original processor, visual encoder and decoder handoff against the parent task. — Both builds passed 95 tests, rejected 100/100 normalization edits and checked a 488-position tiled OCR prompt. [T579](calibration/verification.md#t579-results).

## P329 — Verify Unlimited SVG activity

**Progress** — **1/1 engine tasks complete** (T580). **P1**

- [x] **T580** *(DONE)* T579. Separate visual branch and SVG decoding activity and account for parent parameter sharing. — Both builds passed 97 parent and 28 related tests. All 44 top-k edits failed. Tiled views reuse 474 parameters. [T580](calibration/verification.md#t580-results).

## P330 — Bound conditional arithmetic

**Progress** — **1/1 engine tasks complete** (T581). **P2**

- [x] **T581** *(DONE)* T580. Reconcile 327 Softplus and five conditional scatter sites across 179 paths. — Both builds withheld all 342 affected estimates after edge removal and reproduced the full T559 census. [T581](calibration/verification.md#t581-results).

## P331 — Classify opaque operators

**Progress** — **1/1 engine tasks complete** (T582). **P2**

- [x] **T582** *(DONE)* T581. Recheck topk, searchsorted, index_put_ and build-specific baddbmm without assigning unknown work to zero. — Both builds retained T559 totals. All 152 locked and 150 source edits failed with the original paths restored. [T582](calibration/verification.md#t582-results).

## P332 — Reconcile checkpoint conflicts

**Progress** — **1/1 engine tasks complete** (T583). **P2**

- [x] **T583** *(DONE)* T582. Audit the three DeepSeek FP8 size conflicts and SmolLM dtype declaration against storage evidence. — Both builds reconciled all four byte differences by dtype. Three index conflicts and one dtype mismatch remain. [T583](calibration/verification.md#t583-results).

## P333 — Resolve context evidence

**Progress** — **1/1 engine tasks complete** (T584). **P2**

- [x] **T584** *(DONE)* T583. Check seven unknown context fields against independent BLOOM, Mamba and Falcon-Mamba evidence. — Both builds rejected 21 edits and matched 14 official meta continuations. All seven limits remain unknown. [T584](calibration/verification.md#t584-results).

## P334 — Report verification by architecture

**Progress** — **1/1 engine tasks complete** (T585). **P2**

- [x] **T585** *(DONE)* T584. Break down formula, edge, parameter, cache and execution observations by family and denominator. — Both builds reconciled 38 families, 69 inventories and 2,770 layers. All 69 public reports matched T559. [T585](calibration/verification.md#t585-results).

## P335 — Preserve additional regression controls

**Progress** — **1/1 engine tasks complete** (T586). **P2**

- [x] **T586** *(DONE)* T585. Turn the 2,581 extra T559 mutation probes into reproducible offline controls. — Both builds rejected all 2,581 edits, including 86 losses of required evidence. Restored paths passed. [T586](calibration/verification.md#t586-results).

## P336 — Qualify generative verification depth

**Progress** — **1/1 engine tasks complete** (T587). **P0**

- [x] **T587** *(DONE)* T586. Compare Python, Rust, WASM, protocol readers and both Transformers installations against T559. — Both builds passed 2,387 Python and 93 Rust tests. All 101 native reports matched T559, with the same 19 warnings and 69/75 strict passes. [T587](calibration/verification.md#t587-results).

## P337 — Replay residual mutations

**Progress** — **1/1 engine tasks complete** (T588). **P0**

- [x] **T588** *(DONE)* T587. Reproduce the 113 missed edits and four dense controls on the T587 captures. — Both builds reproduced all 113 misses and rejected four controls. [T588](calibration/verification.md#t588-results).

## P338 — Verify routed attention residuals

**Progress** — **1/1 engine tasks complete** (T589). **P0**

- [x] **T589** *(DONE)* T588. Bind the attention skip, projection and normalization inputs across nine families. — Both builds rejected all 42 attention edits and passed 16 focused tests. [T589](calibration/verification.md#t589-results).

## P339 — Verify mixed dense SwiGLU

**Progress** — **1/1 engine tasks complete** (T590). **P0**

- [x] **T590** *(DONE)* T589. Check dense feed-forward roles and the live residual in DeepSeek and Dots stacks. — Both builds rejected the 12 swaps and passed 24 focused tests. [T590](calibration/verification.md#t590-results).

## P340 — Verify selective residuals

**Progress** — **1/1 engine tasks complete** (T591). **P0**

- [x] **T591** *(DONE)* T590. Bind Mamba and Falcon-Mamba residuals to the mixer output and incoming stream. — Both builds rejected ten residual edits and passed 20 focused tests. [T591](calibration/verification.md#t591-results).

## P341 — Verify RWKV residuals

**Progress** — **1/1 engine tasks complete** (T592). **P0**

- [x] **T592** *(DONE)* T591. Follow both residuals per block and the periodic rescaling in prefill and decode. — Both builds rejected 48 edits and passed 11 focused tests. [T592](calibration/verification.md#t592-results).

## P342 — Verify token lookup sources

**Progress** — **1/1 engine tasks complete** (T593). **P0**

- [x] **T593** *(DONE)* T592. Require the live embedding to consume the declared token IDs across all 69 decoder pairs. — Both builds rejected 137 substitutions. All 69 original pairs passed. [T593](calibration/verification.md#t593-results).

## P343 — Qualify residual verification

**Progress** — **1/1 engine tasks complete** (T594). **P0**

- [x] **T594** *(DONE)* T593. Compare both installations with T587 and require every T588 edit to fail for the intended reason. — Both builds rejected all 113 edits and retained 69/75 strict passes. RWKV decode failed at batch sizes two and three. [T594](calibration/verification.md#t594-results).

## P344 — Replay recurrent mutations

**Progress** — **1/1 engine tasks complete** (T595). **P0**

- [x] **T595** *(DONE)* T594. Freeze the T594 coefficient sample and the separate RWKV operand substitution with clean controls. — Both builds reproduced 193 missed coefficients and one RWKV edge substitution. [T595](calibration/verification.md#t595-results).

## P345 — Verify selective update arithmetic

**Progress** — **1/1 engine tasks complete** (T596). **P0**

- [x] **T596** *(DONE)* T595. Bind selective decode bias, state sum and D readout. Accept equivalent unit coefficients in both modes. — Both builds rejected 55 edits and passed 25 selective tests. [T596](calibration/verification.md#t596-results).

## P346 — Verify grouped update arithmetic

**Progress** — **1/1 engine tasks complete** (T597). **P0**

- [x] **T597** *(DONE)* T596. Check grouped Mamba2 bias, chunk differences, state and readout arithmetic in both modes. — Both builds rejected 28 edits across four public pairs. [T597](calibration/verification.md#t597-results).

## P347 — Verify DeltaNet corrections

**Progress** — **1/1 engine tasks complete** (T598). **P0**

- [x] **T598** *(DONE)* T597. Check the live Gated DeltaNet bias, triangular corrections, memory subtraction and state additions. — Both builds rejected 15 edits and a stale second chunk. [T598](calibration/verification.md#t598-results).

## P348 — Verify per-head scan arithmetic

**Progress** — **1/1 engine tasks complete** (T599). **P0**

- [x] **T599** *(DONE)* T598. Check Zamba updates for every head in both standalone and hybrid layers. — Both builds rejected 32 edits and cross-head substitutions. [T599](calibration/verification.md#t599-results).

## P349 — Verify RWKV prefill recurrence

**Progress** — **1/1 engine tasks complete** (T600). **P0**

- [x] **T600** *(DONE)* T599. Follow the stable read and retained numerator, denominator and peak across the ordered tokens. — Both builds rejected the history substitution and 60 prefill edits. [T600](calibration/verification.md#t600-results).

## P350 — Verify RWKV decode recurrence

**Progress** — **1/1 engine tasks complete** (T601). **P0**

- [x] **T601** *(DONE)* T600. Bind the one-token ratio and each updated state plane to the correct incoming plane and operand roles. — Both builds rejected all 60 decode edits and passed 15 targeted tests. [T601](calibration/verification.md#t601-results).

## P351 — Qualify recurrent verification

**Progress** — **1/1 engine tasks complete** (T602). **P0**

- [x] **T602** *(DONE)* T601. Recheck the offline edits and fresh public outcomes on both installations against T594. — Both builds rejected all 251 edits and preserved 69/75 strict passes. Each passed 1,451 tests. [T602](calibration/verification.md#t602-results).

## P352 — Verify selective scan numerics

**Progress** — **1/1 engine tasks complete** (T603). **P1**

- [x] **T603** *(DONE)* T602. Compare Mamba and Falcon-Mamba to an independent FP64 mixer and challenge a shared skip error. — Both builds passed 13 tests including the shared-error control. [T603](calibration/verification.md#t603-results).

## P353 — Verify Zamba head numerics

**Progress** — **1/1 engine tasks complete** (T604). **P1**

- [x] **T604** *(DONE)* T603. Reconstruct interleaved gates and per-head scans and test head isolation. — Both builds rejected the decode head swap and passed 17 tests. [T604](calibration/verification.md#t604-results).

## P354 — Verify grouped scan numerics

**Progress** — **1/1 engine tasks complete** (T605). **P1**

- [x] **T605** *(DONE)* T604. Check Bamba, Granite MoE Hybrid and Nemotron-H around chunk boundaries against sequential updates. — Both builds detected all six group swaps and passed 35 tests. [T605](calibration/verification.md#t605-results).

## P355 — Verify DeltaNet numerics

**Progress** — **1/1 engine tasks complete** (T606). **P1**

- [x] **T606** *(DONE)* T605. Recompute Qwen3-Next grouped value updates across the 64-token boundary and challenge a missing correction. — Both builds passed 41 tests and detected a cancelled correction. [T606](calibration/verification.md#t606-results).

## P356 — Verify RWKV numerics

**Progress** — **1/1 engine tasks complete** (T607). **P1**

- [x] **T607** *(DONE)* T606. Compare RWKV reads and five stored planes with explicit history and check batch isolation. — Both builds rejected each plane loss and detected both multi-row conflicts. [T607](calibration/verification.md#t607-results).

## P357 — Qualify numerical replay

**Progress** — **1/1 engine tasks complete** (T608). **P1**

- [x] **T608** *(DONE)* T607. Exercise actual exported decode programs, check precision and cache handoffs and publish reproducible offline results. — Both builds passed 55/57 profiles and 714 tests. Two RWKV batch conflicts remain visible. [T608](calibration/verification.md#t608-results).


## P358 — Verify grouped attention numerics

**Progress** — **1/1 engine tasks complete** (T609). **P1**

- [x] **T609** *(DONE)* T608. Reconstruct Llama and Qwen3 probabilities, KV and logits in FP64 and detect a shared scaling error. — Both builds passed nine tests and detected both shared scale and head mapping errors. [T609](calibration/verification.md#t609-results).

## P359 — Verify masked attention numerics

**Progress** — **1/1 engine tasks complete** (T610). **P1**

- [x] **T610** *(DONE)* T609. Check row-specific positions, padding, window eviction and mixed full and sliding layers across the window boundary. — Both builds passed 18 tests including four masked or sliding failure controls. [T610](calibration/verification.md#t610-results).

## P360 — Verify latent attention numerics

**Progress** — **1/1 engine tasks complete** (T611). **P1**

- [x] **T611** *(DONE)* T610. Rebuild DeepSeek-V3 compressed history and expanded attention for both query paths and rotary layouts. — Both builds passed 34 tests and rejected four distinct MLA changes. [T611](calibration/verification.md#t611-results).

## P361 — Verify grouped routing numerics

**Progress** — **1/1 engine tasks complete** (T612). **P1**

- [x] **T612** *(DONE)* T611. Check DeepSeek-V3 group selection, corrected scores, expert IDs, weights and routed plus shared output. — Both builds passed 50 tests, including seven routing errors, an equivalent reorder and two ambiguous cutoffs. [T612](calibration/verification.md#t612-results).

## P362 — Qualify attention replay

**Progress** — **1/1 engine tasks complete** (T613). **P1**

- [x] **T613** *(DONE)* T612. Run exported programs against independent history and publish reproducible offline profiles and failure controls. — Both builds passed all 38 profiles and 776 tests. Both T608 RWKV conflicts remain visible. [T613](calibration/verification.md#t613-results).

## P363 — Verify multimodal numerics

**Progress** — **1/1 engine tasks complete** (T614). **P1**

- [x] **T614** *(DONE)* T613. Check Qwen2.5-VL projected image and video rows, three-axis positions, cache values and logits against FP64 calculations. — Both builds passed 87 tests. One long-video timing conflict remains on 5.26.0. [T614](calibration/verification.md#t614-results).

## P364 — Check packed visual patches

**Progress** — **1/1 engine tasks complete** (T615). **P1**

- [x] **T615** *(DONE)* T614. Recompute Qwen2.5-VL patch projections, window packing, boundaries and axial rotary factors from the packed inputs. — Both builds passed 17 tests. Patch errors stayed below 1.833e-8. [T615](calibration/verification.md#t615-results).

## P365 — Verify visual block arithmetic

**Progress** — **1/1 engine tasks complete** (T616). **P1**

- [x] **T616** *(DONE)* T615. Reconstruct visual attention and gated residuals in FP64 and carry the independent values through the merger, cache and vocabulary head. — Both builds passed 24 tests. All five block mutations propagated to logits. [T616](calibration/verification.md#t616-results).

## P366 — Check temporal and global vision paths

**Progress** — **1/1 engine tasks complete** (T617). **P1**

- [x] **T617** *(DONE)* T616. Exercise two-frame patches, local and per-frame global attention together. Publish the offline profiles and rerun the timing controls. — Both builds passed 238 tests. Two of three profiles verified on the lock and three on source. [T617](calibration/verification.md#t617-results).

## P367 — Verify PixArt conditioning

**Progress** — **1/1 engine tasks complete** (T618). **P1**

- [x] **T618** *(DONE)* T617. Recompute PixArt patch, time, caption, attention, gated residual and denoising outputs on a two-layer CPU fixture. — Both builds passed 16 tests and 42 numerical comparisons. [T618](calibration/verification.md#t618-results).

## P368 — Replay PixArt exports

**Progress** — **1/1 engine tasks complete** (T619). **P1**

- [x] **T619** *(DONE)* T618. Check unrolled square and rectangular Diffusers exports against the independent sample. Publish the offline report and run adjacent regressions. — Both builds passed 302 selected tests and all five PixArt profiles. [T619](calibration/verification.md#t619-results).

## P369 — Restore PixArt size inputs

**Progress** — **1/1 engine tasks complete** (T620). **P1**

- [x] **T620** *(DONE)* T619. Bind resolution and aspect ratio when enabled by the instantiated PixArt model. Check the default, overrides, parameter count and folded export. — Both builds passed 31 tests. Enabled fixtures gained 8,768 parameters. [T620](calibration/verification.md#t620-results).

## P370 — Verify PixArt size numerics

**Progress** — **1/1 engine tasks complete** (T621). **P1**

- [x] **T621** *(DONE)* T620. Recompute both size embeddings and the conditioned denoising sample in FP64. Replay with live inputs and localize single-condition changes. — Both builds passed 38 tests and 62 numerical comparisons in seven profiles. [T621](calibration/verification.md#t621-results).

## P371 — Check PixArt conditioning paths

**Progress** — **1/1 engine tasks complete** (T622). **P1**

- [x] **T622** *(DONE)* T621. Verify size and timestep sources through the ordered join and modulation on GraphIR. Reject mutations, classify missing evidence and rerun adjacent checks. — Both builds passed 542 regression tests and 23 overlapping focused tests. Both CLI graph variants passed. [T622](calibration/verification.md#t622-results).

## P372 — Locate RWKV decode divergence

**Progress** — **1/1 engine tasks complete** (T623). **P1**

- [x] **T623** *(DONE)* T622. Check the first attention key mix and all five cache planes against explicit history, retaining partial evidence at the first failing step. — Both builds passed 74 selected tests and retained the two batch conflicts. [T623](calibration/verification.md#t623-results).

## P373 — Verify FLUX stream numerics

**Progress** — **1/1 engine tasks complete** (T624). **P1**

- [x] **T624** *(DONE)* T623. Recompute text and latent paths through joint and single blocks, including guidance, rotary positions and live export replay. — Both builds passed 64 tests and four FLUX profiles with 51 tensor comparisons. [T624](calibration/verification.md#t624-results).

## P374 — Protect Wan image conditioning

**Progress** — **1/1 engine tasks complete** (T625). **P1**

- [x] **T625** *(DONE)* T624. Keep image and text tokens in their respective projections. Test the split, paired image positions and neighboring text-only profiles. — Both builds passed 87 tests. Rust rejected the wrong split and flagged synthetic length. [T625](calibration/verification.md#t625-results).

## P375 — Verify Wan video numerics

**Progress** — **1/1 engine tasks complete** (T626). **P1**

- [x] **T626** *(DONE)* T625. Recompute video patches, axial attention, conditioning and reconstruction. Check text and image paths in eager and exported programs. — Both builds passed 627 selected tests and all six Wan profiles. [T626](calibration/verification.md#t626-results).

## P376 — Verify Wan image conditioning paths

**Progress** — **1/1 engine tasks complete** (T627). **P1**

- [x] **T627** *(DONE)* T626. Check Wan image and text joins, paired positions, separate and shared attention operands and their output in folded and full graphs. — Both builds passed 81 tests and matched both CLI image graphs. [T627](calibration/verification.md#t627-results).

## P377 — Isolate numerical conflicts

**Progress** — **1/1 engine tasks complete** (T628). **P1**

- [x] **T628** *(DONE)* T627. Replay the same RWKV rows individually and the same Qwen2.5-VL tokens with independently computed positions. Preserve native results and separate diagnostic evidence. — Both builds passed 109 tests and all 140 diagnostic comparisons. [T628](calibration/verification.md#t628-results).

## P378 — Verify Stable Audio numerics

**Progress** — **1/1 engine tasks complete** (T629). **P1**

- [x] **T629** *(DONE)* T628. Check a Stable Audio denoising step against FP64, including duration and time conditioning, grouped attention, partial rotary embeddings and live export replay. — Both builds passed 696 tests including nine Stable Audio profiles. [T629](calibration/verification.md#t629-results).

## P379 — Check Stable Audio input dimensions

**Progress** — **1/1 engine tasks complete** (T630). **P1**

- [x] **T630** *(DONE)* T629. Use the effective Stable Audio latent length and conditioning dimensions. Verify the pinned default against full expansion and explicit sizing. — Both builds passed 208 tests and reproduced default and explicit CLI counts. [T630](calibration/verification.md#t630-results).

## P380 — Verify Stable Audio conditioning paths

**Progress** — **1/1 engine tasks complete** (T631). **P0**

- [x] **T631** *(DONE)* T630. Bind text, global and timestep projections to the active prefix and check the exact output crop in folded and full graphs. — Both builds passed 128 checks and rejected all four edits on both saved graphs. [T631](calibration/verification.md#t631-results).

## P381 — Preserve Stable Audio projection outputs

**Progress** — **1/1 engine tasks complete** (T632). **P0**

- [x] **T632** *(DONE)* T631. Export text and both time embeddings with their official names and shapes. Check equal and unequal widths, counts and reader compatibility. — Both builds passed 73 tests. Rust accepted old and new GraphIR v1 files. [T632](calibration/verification.md#t632-results).

## P382 — Measure Stable Audio duration conditioning

**Progress** — **1/1 engine tasks complete** (T633). **P1**

- [x] **T633** *(DONE)* T632. Check raw seconds and text through their projections, both joins and one DiT step against independent arithmetic, including export replay. — Both builds passed 146 tests and 30/30 diffusion profiles. [T633](calibration/verification.md#t633-results).

## P383 — Challenge diffusion operand order

**Progress** — **1/1 engine tasks complete** (T634). **P1**

- [x] **T634** *(DONE)* T633. Probe FLUX, Wan and PixArt with shape-preserving edits. Reject confirmed false matches and retain valid and missing-evidence controls. — Both builds passed 191 checks and three BF16 ATen controls. [T634](calibration/verification.md#t634-results).

## P384 — Verify multi-step generation

**Progress** — **1/1 engine tasks complete** (T635). **P1**

- [x] **T635** *(DONE)* T634. Check a deterministic diffusion schedule and cache handoffs beyond single-token decoding against independent full-history calculations. — Both builds passed 222 tests, 42 attention and 32 diffusion profiles. [T635](calibration/verification.md#t635-results).

## P385 — Reassess strict public blockers

**Progress** — **1/1 engine tasks complete** (T636). **P1**

- [x] **T636** *(DONE)* T635. Replay the six original releases in both installations and compare failure stages with the pinned baseline. Preserve exclusions and partial evidence. — Both builds reproduced 69/75 strict passes and the six earlier blockers. All 457 component controls passed. [T636](calibration/verification.md#t636-results).

## P386 — Audit regression and coverage

**Progress** — **1/1 engine tasks complete** (T637). **P2**

- [x] **T637** *(DONE)* T636. Run offline Python and Rust regression gates, remeasure the numerical and public cohorts and reconcile warnings and exclusions. — Each build passed all 2,932 Python and 93 Rust CLI/PyO3 tests. The 19 warnings matched T594. [T637](calibration/verification.md#t637-results).

## P387 — Verify RWKV row isolation

**Progress** — **1/1 engine tasks complete** (T638). **P0**

- [x] **T638** *(DONE)* T637. Bind RWKV shifts to the actual batch and time axes. Replay a two-line upstream candidate on private copies and check valid, corrupt and incomplete graphs. — Both native and both candidate environments passed 65 checks. Only the candidate verified multiple rows. [T638](calibration/verification.md#t638-results).

## P388 — Verify batched RWKV exports

**Progress** — **1/1 engine tasks complete** (T639). **P0**

- [x] **T639** *(DONE)* T638. Check two cached steps against independent full-prefix logits and all five state planes per layer for two and three rows. Keep native and candidate evidence separate. — Native 55/59 and candidate 59/59 on both builds. All 78 recurrent tests passed in each environment. [T639](calibration/verification.md#t639-results).

## P389 — Use effective video timing

**Progress** — **1/1 engine tasks complete** (T640). **P0**

- [x] **T640** *(DONE)* T639. Calculate Qwen2.5-VL temporal indices from the effective FP32 intervals. Reject unrepresentable intervals and preserve genuine continuation conflicts. — Both builds passed the raw and packed boundary controls. The native long-video conflict remains visible. [T640](calibration/verification.md#t640-results).

## P390 — Verify masked video continuation

**Progress** — **1/1 engine tasks complete** (T641). **P1**

- [x] **T641** *(DONE)* T640. Exercise full prefix masks through two cached steps. Localize wrong position lengths before attention and test the source fixes on a private lock copy. — The lock passed 2/4, either edit 3/4 and both edits or native source 4/4. All 114 targeted tests passed in each environment. [T641](calibration/verification.md#t641-results).

## P391 — Reconcile generation results

**Progress** — **1/1 engine tasks complete** (T642). **P1**

- [x] **T642** *(DONE)* T641. Run both native numerical matrices and isolated candidate controls, verify report origins and review the affected regression gates. — Native builds passed 131/137 and 133/137. Both copies passed 137/137. Each native build passed 1,399 targeted Python and 93 Rust tests. [T642](calibration/verification.md#t642-results).

## P392 — Verify retained MLA cache

**Progress** — **1/1 engine tasks complete** (T643). **P0**

- [x] **T643** *(DONE)* T642. Bind both compressed DeepSeek outputs to the exact updates used by attention. Check concatenation, one-token growth and round-tripped boundary evidence for V2, V3 and V3.2. — All three DeepSeek families reject swapped cache outputs. Both builds passed 39 focused tests. [T643](calibration/verification.md#t643-results).

## P393 — Verify RWKV state storage

**Progress** — **1/1 engine tasks complete** (T644). **P0**

- [x] **T644** *(DONE)* T643. Check all five ordered state planes against the serialized ports, stack geometry and write views. Keep missing evidence distinct from contradictory data. — Folded and full storage controls passed. Each native build passed 44 tests and each isolated copy passed 20. [T644](calibration/verification.md#t644-results).

## P394 — Replay chunked history through export

**Progress** — **1/1 engine tasks complete** (T645). **P1**

- [x] **T645** *(DONE)* T644. Hand off native chunked histories to two consecutive single-token SDPA exports. Check valid tokens and named states against independent FP64 prefixes, including mixed windows and compressed MoE. — Both builds passed 46/46 profiles. The 166 new measurements stayed below 7.34e-7 absolute error. [T645](calibration/verification.md#t645-results).

## P395 — Reconcile cache verification

**Progress** — **1/1 engine tasks complete** (T646). **P1**

- [x] **T646** *(DONE)* T645. Recheck numerical baselines and candidate copies separately, replay affected pinned releases and run the regression gates in both framework environments. — Native 135/141 and 137/141, isolated copies 141/141. Each build retained 69/75 public passes and passed 1,851 targeted Python and 93 Rust tests. [T646](calibration/verification.md#t646-results).

## P396 — Verify MLA query layout

**Progress** — **1/1 engine tasks complete** (T647). **P0**

- [x] **T647** *(DONE)* T646. Bind direct and low-rank Q projections to their head view, transpose and split. Exercise equal axes, wrong owners and missing evidence. — Eight red cases now pass. Both builds passed 44 checks. [T647](calibration/verification.md#t647-results).

## P397 — Verify MLA key and value layout

**Progress** — **1/1 engine tasks complete** (T648). **P0**

- [x] **T648** *(DONE)* T647. Verify KV expansion, head transpose, port split and both writes of the assembled key before SDPA in prefill and decode. — Both builds rejected all 80 attribute edits and passed 74 tests. [T648](calibration/verification.md#t648-results).

## P398 — Check equal axes across attention types

**Progress** — **1/1 engine tasks complete** (T649). **P0**

- [x] **T649** *(DONE)* T648. Exercise MHA, GQA and MQA with head and sequence collisions. Correct any demonstrated axis false positives. — Ten equal-axis edits rejected per build. No additional dense-path defect reproduced. [T649](calibration/verification.md#t649-results).

## P399 — Connect graph and numerical controls

**Progress** — **1/1 engine tasks complete** (T650). **P1**

- [x] **T650** *(DONE)* T649. Compare the same Q and KV edits in serialized graphs and live exports with independent full-prefix outputs. Restore both controls. — Both axis changes fail graph and numerical checks on each build. Restoration is exact. [T650](calibration/verification.md#t650-results).

## P400 — Check multimodal position and cache continuity

**Progress** — **1/1 engine tasks complete** (T651). **P1**

- [x] **T651** *(DONE)* T650. Check the per-row positions and actual retained values handed across two Qwen2.5-VL steps, including padding and a changed cache control. — Both builds passed 53 tests including four single-bit handoff edits. [T651](calibration/verification.md#t651-results).

## P401 — Check generation conditioning

**Progress** — **1/1 engine tasks complete** (T652). **P1**

- [x] **T652** *(DONE)* T651. Audit image, video and audio generation conditioning with operand edits. Close demonstrated gaps using existing graph evidence. — Both builds passed 183 tests including paired BF16 Wan and three known warnings. [T652](calibration/verification.md#t652-results).

## P402 — Recheck six blocked releases

**Progress** — **1/1 engine tasks complete** (T653). **P1**

- [x] **T653** *(DONE)* T652. Replay independent evidence for all six blockers. Compare available implementation sources and report unresolved requirements separately from native passes. — All 61 references and 457 tests per build agreed. All 24 original calls remain blocked. [T653](calibration/verification.md#t653-results).

## P403 — Reconcile generative verification

**Progress** — **1/1 engine tasks complete** (T654). **P1**

- [x] **T654** *(DONE)* T653. Run both environments, full regression gates, pinned public batches and synthetic matrices. Keep native and candidate results separate. — Each build passed 3,006 Python and 93 Rust tests. Strict 69/75. Native 135/141 and 137/141, copies 141/141. [T654](calibration/verification.md#t654-results).

## P404 — Verify Whisper cross-attention prefill

**Progress** — **1/1 engine tasks complete** (T655). **P0**

- [x] **T655** *(DONE)* T654. Check Whisper decoder Q scaling, encoder K/V, head layouts, SDPA and the live output projection. Test equal and unequal axes, absent evidence and restoration. — Each build passed 95 tests, including equal-axis, unequal-axis and singleton controls. [T655](calibration/verification.md#t655-results).

## P405 — Check Whisper cross-attention cache reads

**Progress** — **1/1 engine tasks complete** (T656). **P0**

- [x] **T656** *(DONE)* T655. Follow each decode K/V input through the fixed cross cache. Reject interchanged roles, layers, self caches and inconsistent boundaries. — Both builds passed 19 tests. Six reads and their missing-edge controls were checked. [T656](calibration/verification.md#t656-results).

## P406 — Compare Whisper exports with independent outputs

**Progress** — **1/1 engine tasks complete** (T657). **P1**

- [x] **T657** *(DONE)* T656. Check small CPU prefill and two decode calls against independent full-prefix calculations. Compare live graph edits and exact restoration. — Both builds passed 28 FP64 comparisons and rejected all ten live edits. Restored logits were bit-identical. [T657](calibration/verification.md#t657-results).

## P407 — Replay speech and adjacent attention checks

**Progress** — **1/1 engine tasks complete** (T658). **P1**

- [x] **T658** *(DONE)* T657. Replay the pinned Whisper configuration and mutation controls, then run offline regression, lint and type checks on both native builds. — Each build rejected 60/60 edits on Large v3 and passed 3,012 Python and 93 Rust tests. The 19 warnings matched baseline. [T658](calibration/verification.md#t658-results).

## P408 — Verify DeepSeek V2 complex RoPE

**Progress** — **1/1 engine tasks complete** (T659). **P0**

- [x] **T659** *(DONE)* T658. Bind the complex phase to unit magnitude, ordered position and frequency inputs and the configured multiplier in V2 and V2 Lite. — Each build passed 55 tests and rejected all four edits on the V2 pins. [T659](calibration/verification.md#t659-results).

## P409 — Verify interleaved MLA rotation

**Progress** — **1/1 engine tasks complete** (T660). **P0**

- [x] **T660** *(DONE)* T659. Check both trigonometric scales, their shared frequency grid and the position source for V3, R1 and V3.2. — Each build passed 86 tests. Both checks rejected 16/16 edits across five pinned releases. [T660](calibration/verification.md#t660-results).

## P410 — Compare live MLA rotation edits

**Progress** — **1/1 engine tasks complete** (T661). **P0**

- [x] **T661** *(DONE)* T660. Replay CPU exports against independent FP64 logits. Require the graph and numerical checks to reject single edits and accept restoration. — Both builds passed 50 profiles with 1,476 measurements and rejected 15/15 live edits. [T661](calibration/verification.md#t661-results).

## P411 — Verify Whisper decoder normalization

**Progress** — **1/1 engine tasks complete** (T662). **P0**

- [x] **T662** *(DONE)* T661. Check LayerNorm parameter order, epsilon and residual connections in the live decoder path. — Each build passed 11 tests and rejected all six live normalization edits. [T662](calibration/verification.md#t662-results).

## P412 — Verify Whisper self attention

**Progress** — **1/1 engine tasks complete** (T663). **P1**

- [x] **T663** *(DONE)* T662. Check Q/K/V ownership, head axes, causal mask and the projected residual before cross attention. — Both builds passed 14 tests, including two live self-attention edits. [T663](calibration/verification.md#t663-results).

## P413 — Verify Whisper self cache handoffs

**Progress** — **1/1 engine tasks complete** (T664). **P1**

- [x] **T664** *(DONE)* T663. Check each decoder layer's self K/V history, append, attention read and returned cache. Test two live decode steps. — Both builds passed 16 tests, six live cache edits and 92/92 Large v3 controls. [T664](calibration/verification.md#t664-results).

## P414 — Verify BART decoder cross attention

**Progress** — **1/1 engine tasks complete** (T665). **P1**

- [x] **T665** *(DONE)* T664. Check the official BART decoder memory and cached cross paths with their own projection, scale and normalization rules. — Both builds passed 21 attention and 47 adjacent tests. Two live BART edits failed as expected. [T665](calibration/verification.md#t665-results).

## P415 — Replay generative model verification

**Progress** — **1/1 engine tasks complete** (T666). **P1**

- [x] **T666** *(DONE)* T665. Run the pinned public cohorts, numerical matrices, mutation controls and offline regression on locked and source builds. Keep native results separate from patched copies. — Both builds passed 3,042 Python and 93 Rust tests and 69/75 public releases. Native numerics passed 139/145 and 141/145. Both isolated copies passed 145/145. [T666](calibration/verification.md#t666-results).

## P416 — Bound learned decoder positions

**Progress** — **1/1 engine tasks complete** (T667). **P0**

- [x] **T667** *(DONE)* T666. Reject out-of-table BART and Whisper prefill and cached decode positions. Check the exact boundary against CPU. — Each build passed 31 tests, including eight CPU boundary controls. [T667](calibration/verification.md#t667-results).

## P417 — Verify BART decoder evidence

**Progress** — **1/1 engine tasks complete** (T668). **P0**

- [x] **T668** *(DONE)* T667. Verify ordered BART ports, cache ownership, storage, lengths and output role in strict Model Evidence checks. — Both builds passed 54 tests and eight real reports and rejected all eight storage and length edits. [T668](calibration/verification.md#t668-results).

## P418 — Verify BART self attention

**Progress** — **1/1 engine tasks complete** (T669). **P0**

- [x] **T669** *(DONE)* T668. Bind BART prefill projections, head axes, causal mask, residual and post-normalization to the active path. — Each build passed 28 tests with singleton, equal-axis and missing-edge controls. [T669](calibration/verification.md#t669-results).

## P419 — Verify BART self cache handoffs

**Progress** — **1/1 engine tasks complete** (T670). **P0**

- [x] **T670** *(DONE)* T669. Verify history, position offset, K/V append, attention read and returned states in BART decode. — Both builds passed 30 tests with independent mask, lookup, cache and return edits. [T670](calibration/verification.md#t670-results).

## P420 — Compare BART exports with FP64

**Progress** — **1/1 engine tasks complete** (T671). **P1**

- [x] **T671** *(DONE)* T670. Compare synthetic BART prefill and two exported decode steps against independent double-precision logits and caches. Replay live faults. — Each build passed 31 FP64 comparisons and rejected all six live edits. [T671](calibration/verification.md#t671-results).

## P421 — Verify T5 component boundaries

**Progress** — **1/1 engine tasks complete** (T672). **P1**

- [x] **T672** *(DONE)* T671. Check T5 family encoder and decoder ports, output roles and actual decode behavior. Keep head width independent of model width. — Each build passed 76 tests, 24 CPU exports, 18 archived reports and six separate effective UMT5 controls. [T672](calibration/verification.md#t672-results).

## P422 — Recheck MLA positions and scaling

**Progress** — **1/1 engine tasks complete** (T673). **P1**

- [x] **T673** *(DONE)* T672. Audit DeepSeek position input and rotary scaling evidence with single mutations and missing observations. — Both builds passed 117 tests and rejected all 66 edits on the five pinned releases. [T673](calibration/verification.md#t673-results).

## P423 — Replay generative verification

**Progress** — **1/1 engine tasks complete** (T674). **P1**

- [x] **T674** *(DONE)* T673. Replay public cohorts, numerical comparisons, mutation controls and offline regression on both builds. Separate native and patched results. — Both builds passed 3,076 Python tests, 93 Rust tests and 69/75 public releases. Native numerics passed 139/145 and 141/145. Each isolated copy passed 145/145. [T674](calibration/verification.md#t674-results).

## P424 — Reject encoder decode

**Progress** — **1/1 engine tasks complete** (T675). **P0**

- [x] **T675** *(DONE)* T674. Reject decode after resolving text and audio encoder aliases. Preserve encoder prefill and supported decoder selection. — Both builds passed 15 tests, including seven encoder routes and automatic Whisper decode. [T675](calibration/verification.md#t675-results).

## P425 — Require cached decoder execution

**Progress** — **1/1 engine tasks complete** (T676). **P0**

- [x] **T676** *(DONE)* T675. Stop unsupported seq2seq and music decoders before a prompt can be reported as a cached step. — Both builds passed 15 tests. Eight seq2seq families, MusicGen and EnCodec rejected false decode. [T676](calibration/verification.md#t676-results).

## P426 — Reject invalid archived decode evidence

**Progress** — **1/1 engine tasks complete** (T677). **P0**

- [x] **T677** *(DONE)* T676. Replay old encoder and decoder reports, including single-token prompts. Require mode and cache evidence in strict verification. — Each build passed 47 tests and correctly classified 20 old reports, closing 12 false passes. [T677](calibration/verification.md#t677-results).

## P427 — Verify public rotary inputs

**Progress** — **1/1 engine tasks complete** (T678). **P0**

- [x] **T678** *(DONE)* T677. Bind Llama, Qwen and Mistral rotary paths to ordered public position descriptors. Retest MLA. — Each build passed 127 tests, including six public position edits per dense and MLA case. [T678](calibration/verification.md#t678-results).

## P428 — Extend cached translation decoders

**Progress** — **1/1 engine tasks complete** (T679). **P1**

- [x] **T679** *(DONE)* T678. Check M2M100, Marian and Pegasus-X against full CPU prefixes, folded meta graphs and strict cache evidence. Enable only verified paths. — Each build passed 95 tests, 18 translation CPU exports, 12 built-in reports and all 20 archive controls. [T679](calibration/verification.md#t679-results).

## P429 — Verify T5 self attention

**Progress** — **1/1 engine tasks complete** (T680). **P1**

- [x] **T680** *(DONE)* T679. Verify encoder and decoder projections, head axes, unscaled scores, masks and attention outputs on supported T5 paths. — Both builds passed 44 tests and matched ten archived dense prefill paths. Two LongT5 encoder paths remain unsupported. [T680](calibration/verification.md#t680-results).

## P430 — Verify T5 cross attention and state

**Progress** — **1/1 engine tasks complete** (T681). **P1**

- [x] **T681** *(DONE)* T680. Check memory projection, fixed cross cache, growing self cache and returned decoder states. — Both builds passed 60 tests and 24 path checks on twelve archived decoder graphs. [T681](calibration/verification.md#t681-results).

## P431 — Verify T5 relative position bias

**Progress** — **1/1 engine tasks complete** (T682). **P1**

- [x] **T682** *(DONE)* T681. Check buckets, layer ownership, sharing and representative expansion, separating per-layer variants. — Both builds passed 48 tests and matched 16 archived dense paths with independent configurations. [T682](calibration/verification.md#t682-results).

## P432 — Verify T5 block and output paths

**Progress** — **1/1 engine tasks complete** (T683). **P1**

- [x] **T683** *(DONE)* T682. Check RMSNorm, feed-forward activation and gating, residuals and task-specific output scaling. — Both builds passed 85 tests and 16 archived dense block checks. [T683](calibration/verification.md#t683-results).

## P433 — Compare T5 exports with FP64

**Progress** — **1/1 engine tasks complete** (T684). **P1**

- [x] **T684** *(DONE)* T683. Compare an independent double-precision reference to synthetic CPU prefill and two decode steps with live fault controls. — Each build checked 124 comparisons and rejected all 24 live faults. Three raw mT5 logits checks required separate FP32 and normalized comparisons. [T684](calibration/verification.md#t684-results).

## P434 — Recheck unresolved public and numerical cases

**Progress** — **1/1 engine tasks complete** (T685). **P1**

- [x] **T685** *(DONE)* T684. Reproduce the six blocked public releases and native numerical conflicts against pinned sources. Keep isolated patches separate. — Both builds reproduced all six release blockers and native conflicts. All 61 pinned source digests matched. [T685](calibration/verification.md#t685-results).

## P435 — Replay generative verification

**Progress** — **1/1 engine tasks complete** (T686). **P1**

- [x] **T686** *(DONE)* T685. Run both dependency environments, public cohorts, numerical matrices, corruption tests, reader compatibility and full regression. — Both builds passed 3,196 Python and 93 Rust tests with unchanged warnings. All 32 conformance reports and 69 successful public reports per build matched T674. Native numerics remain 139/145 and 141/145, isolated copies 145/145. [T686](calibration/verification.md#t686-results).


## P436 — Verify resolved model classes

**Progress** — **1/1 engine tasks complete** (T687). **P0**

- [x] **T687** *(DONE)* T686. Resolve the causal task class from the pinned declaration and official local mapping. Compare it with `resolved_class` on archive replay. Reject 69/69 substitutions with `BertForSequenceClassification`. Test missing class evidence and legitimate base, pooled and nested model selections separately. — Both builds kept 69/69 originals and rejected 69/69 class substitutions. [T687](calibration/verification.md#t687-results).

### Archive replay and acceptance checks

At `f814b5f`, [T686](calibration/verification.md#t686-results) captured
69 successful public reports. The capture runner checked each full official
model. Replaying only the archived reports against their original configs
and locks accepted the following edits on **each** Transformers build.

| Independent edit to a fresh copy | Accepted at baseline | Required rejections | Task |
| --- | ---: | ---: | --- |
| Substitute the resolved class | 69 | 69 | T687 |
| Add 1,024 to unique, dense FFN and both active counts together | 69 | 69 | T688 |
| Move one parameter from attention or SSM to dense FFN | 69 | 69 | T689 |
| Add one to both active counts on routed models | 18 | 18 | T690 |
| Change prefill `cache_len` from 0 to 127 | 69 | 69 | T691 |
| **Total per build** | **294** | **294** | |

Replay native `evidence validate`, then [verify_sources and evaluate](src/llm_dag_tracer/verify.py)
with strict mode, captured identity and both prefill and decode required.
Keep all 69 originals passing. Retain the 138 existing rejection controls
for hidden size and prefill logits width. Check the failing field, remove
the evidence separately and restore the original after each edit.

Reuse the [full-depth inventory checks](tests/generative_cohort.py) in
the Python API and CLI. The independent inventory already detected 225
class and parameter edits per build. Use the official local config and
meta model without weights or remote code. Report which checks ran.
Missing required proof must fail strict verification with an explicit
unknown or unsupported result. Keep GraphIR and Model Evidence compatible
and leave model-card policy in the downstream consumer.

## P437 — Recompute unique parameters from the full model

**Progress** — **1/1 engine tasks complete** (T688). **P0**

- [x] **T688** *(DONE)* T687. Build the full official causal model on meta from the independently bound config. Count unique parameter objects after tying weights. Check folded and full reports, tied and untied heads, buffers and aliases. Reject all 69 coordinated count edits even when the breakdown still sums to the reported total. — 69/69 coherent count substitutions failed per build. Full model aliases and buffers agreed. [T688](calibration/verification.md#t688-results).

## P438 — Verify parameter ownership

**Progress** — **1/1 engine tasks complete** (T689). **P0**

- [x] **T689** *(DONE)* T688. Derive embedding, head, attention or SSM, norm, dense FFN, router, routed and shared expert counts from module ownership. Detect overlaps and unassigned objects. Reject all 69 transfers with the affected categories identified, including cases where total and active counts agree. — 69/69 transfers failed on both affected categories per build. [T689](calibration/verification.md#t689-results).

## P439 — Recompute active MoE parameters

**Progress** — **1/1 engine tasks complete** (T690). **P0**

- [x] **T690** *(DONE)* T689. Derive per-token active parameters with and without embeddings from actual expert banks, top-k, shared branches and always-active layers. Keep batch expert usage separate. Reject 18/18 paired count edits and retain dense and hybrid controls. — 18/18 paired active edits failed on both fields per build. All 69 originals passed. [T690](calibration/verification.md#t690-results).

## P440 — Verify prefill and decode state

**Progress** — **1/1 engine tasks complete** (T691). **P0**

- [x] **T691** *(DONE)* T690. Check the tracer's zero-history prefill contract against the archived length and ports. Reject 69/69 nonzero prefill histories. Test missing lengths, one-token prompts, valid cached steps and fixed recurrent state without conflating state size with history length. — Per build 69/69 prompts and all 294/294 combined edits failed. Both CLI controls and 138 width checks held. [T691](calibration/verification.md#t691-results).

## P441 — Bind encoder and decoder evidence to the task

**Progress** — **1/1 engine tasks complete** (T692). **P0**

- [x] **T692** *(DONE)* T691. Verify Whisper, BART and T5 component classes and ordered output roles, ranks, lengths and widths with and without an explicit task. A changed Whisper decoder class must not disable the parent inventory check. Reject BART encoder length changes and T5 encoder class substitutions. Test missing evidence and restore each valid pair. — Both builds rejected 72/72 paired edits and preserved all 32 conformance files. The two BART port checks increased matches to 391. [T692](calibration/verification.md#t692-results).

## P442 — Verify translation decoder self attention

**Progress** — **1/1 engine tasks complete** (T693). **P1**

- [x] **T693** *(DONE)* T692. Extend the BART self-attention checks to Marian, M2M100 and Pegasus-X. Follow live Q/K/V projections, head axes, scaling, masks, cache append and returns in prefill and decode. Test folded and full graphs against the [T679 CPU controls](calibration/verification.md#t679-results) with same-shape swaps and missing edges. — Both builds matched 32/32 self-attention paths and passed the T679 CPU controls. [T693](calibration/verification.md#t693-results).

## P443 — Verify translation decoder cross attention

**Progress** — **1/1 engine tasks complete** (T694). **P1**

- [x] **T694** *(DONE)* T693. Check projected encoder memory in prefill and fixed cross K/V reads during decode. Swap self and cross states at equal lengths, then use different lengths to expose axis errors. Require both attention diagnostics to match on all four families, up from BART alone. — Both diagnostics matched 32/32 graphs per build. All 24 cross-attention controls passed. [T694](calibration/verification.md#t694-results).

## P444 — Verify LongT5 local attention

**Progress** — **1/1 engine tasks complete** (T695). **P1**

- [x] **T695** *(DONE)* T694. Check LongT5 encoder block partitioning, neighboring windows, padding, masks and relative bias against the official local implementation. Test lengths just below, at and above a block boundary. Mutate one neighbor, mask or bucket at a time and preserve decoder coverage. — Both builds passed 166 tests and 12/12 pinned LongT5 traces including lengths 127–129. [T695](calibration/verification.md#t695-results).

## P445 — Verify LongT5 transient global attention

**Progress** — **1/1 engine tasks complete** (T696). **P1**

- [x] **T696** *(DONE)* T695. Verify global block assignment, aggregation, normalization, relative bias and the joint local and global attention path. Exercise partial and padded blocks. Check an independent small CPU example and reject dropped, duplicated or misrouted global tokens. — Both builds passed 626 tests, including 13 valid queries against an independent FP64 reference. [T696](calibration/verification.md#t696-results).

## P446 — Reconcile parent and component parameters

**Progress** — **1/1 engine tasks complete** (T697). **P1**

- [x] **T697** *(DONE)* T696. Compare full parent meta inventories with component reports for encoder-decoder and multimodal models. Account for projections, task heads, parent-only weights and sharing across components. Reject double counting and missing projections. Preserve partial status when a component is unavailable. — Both builds rejected 24/24 formerly accepted parent edits and retained partial tower status. All 32 conformance files matched. [T697](calibration/verification.md#t697-results).

## P447 — Measure gaps in operator accounting

**Progress** — **1/1 engine tasks complete** (T698). **P1**

- [x] **T698** *(DONE)* T697. Rank uncounted operators by measured contribution on pinned generative traces. Add independent formulas and CPU counter checks for the highest-impact supported cases. Compare folded expansion with full-depth prefill and decode. Report MACs, other arithmetic and unresolved work separately. Keep incomplete totals partial. — Both 179-path censuses retained their MACs. The lock gained 49,152 verified output FLOPs. Source SDPA and all conditional work stayed unchanged. [T698](calibration/verification.md#t698-results).

## P448 — Locate mT5 numerical divergence

**Progress** — **1/1 engine tasks complete** (T699). **P1**

- [x] **T699** *(DONE)* T698. Reproduce the [three raw mT5 logit deviations](calibration/verification.md#t684-results) with seed 665. Compare FP32 and independent FP64 intermediates through attention, residuals, FFN, final norm and head. Locate the first divergence across multiple seeds. Retain raw and normalized errors, unchanged global tolerances and live fault controls. — Both builds reproduced all three seed-665 raw deviations at the head. All 420 pre-head comparisons passed across three seeds with unchanged tolerances. [T699](calibration/verification.md#t699-results).

## P449 — Establish precision-specific numerical checks

**Progress** — **1/1 engine tasks complete** (T700). **P1**

- [x] **T700** *(DONE)* T699. Compare supported FP32, BF16 and FP16 prefill and cached steps with the same FP64 full-prefix reference. Record actual compute dtype, device, absolute and relative errors for logits and state. Validate thresholds on separate seeds and injected faults. List unsupported combinations and implicit promotions. — All 36 held-out CPU chains passed per build. Both logits and cache checks detected all 108 affected steps. Global tolerances are unchanged. [T700](calibration/verification.md#t700-results).

## P450 — Recheck native framework conflicts

**Progress** — **1/1 engine tasks complete** (T701). **P1**

- [x] **T701** *(DONE)* T700. Replay [T685](calibration/verification.md#t685-results) on pinned builds and any available upstream fix. Check RWKV batch isolation for batches two and three and Qwen2.5-VL padded video continuation positions. Record versions and first divergent tensors. Track native 139/145 and 141/145 separately from isolated 145/145 results. Require unmodified runs to credit upstream fixes. — Native lock 139/145, pinned source and upstream 34e382a 141/145. Both isolated copies passed 145/145. Four native RWKV conflicts remain. [T701](calibration/verification.md#t701-results).

## P451 — Replay both environments and audit coverage

**Progress** — **1/1 engine tasks complete** (T702). **P1**

- [x] **T702** *(DONE)* T701. Repeat T686 offline on locked and source Transformers. Require 69/69 clean archived reports, 294/294 rejected edits per build and all previous controls. Compare native public coverage against 69/75 with gated Llama excluded. Replay numerical matrices, 32 conformance reports, Python and Rust readers, legacy and invalid inputs, and full regression. Account for every changed result and require no new warnings against the 19-warning baseline. — Both builds passed 3,383 Python and 93 Rust tests with 19 unchanged warnings, 69/69 originals, 294/294 edits and all 138 width controls. Public coverage remains 69/75. [T702](calibration/verification.md#t702-results).

Recheck the six unresolved releases against their pinned declarations.
Track DeepSeek-V4.1-Flash inference paths, DeepSeek-OCR and Unlimited-SVG
vision and parent connections, OpenELM-270M full-model equivalence,
xLSTM-7b kernels and Phi-3.5-MoE task selection, LongRoPE and logits dtype.
Report native execution, publisher sources, independent implementations,
weight headers and numerical controls separately for each release.

## P452–P475 design and acceptance

At `87e28c5`, use the two [T702](calibration/verification.md#t702-results)
installations and their 15 + 54 successful captures. Run native validation
before strict source replay with captured identity and both modes. Make
each edit on a fresh copy, require the targeted diagnostic, restore the
original and test missing evidence separately. Both builds agreed.

| Edit | Accepted per build | Target |
| --- | ---: | --- |
| Toggle prompt folding | 69/69 | T703 |
| Move the last member to another same-label representative | 8/8 | T704 |
| Exchange two such members preserving both counts | 4/5 | T705 |
| Replace prompt logits dtype with float64 | 69/69 | T707 |
| Raise prompt coverage from partial to complete | 69/69 | T708 |
| Increment expanded FLOPs or activation bytes, separately | 2/2 each sampled | T709 |
| Invent 100 sparse PLE parameters | 2/2 sampled | T710 |

The two spot checks used Qwen2.5-7B-Instruct and DeepSeek-V2-Lite.
Adding a future optional subtotal to those reports also caused two
false rejections in strict replay. Preserve the 294 T702 edits and 138
width controls. Use the official full-depth local model for structure.
Runtime claims require matching original GraphIR or an independent
execution. Report unavailable evidence explicitly and keep both public
formats independent. Do not download weights or execute remote code.
For T719–T724 separate native task support, publisher and third-party
sources, headers and observed numerics. Credit only the scope tested.

## P452 — Verify folding across traces

**Progress** — **1/1 engine tasks complete** (T703). **P0**

- [x] **T703** *(DONE)* T702. Check locked causal prefill and decode folding against each other and the shared layer map. Reject all 69 flipped prompt flags per build. Cover missing observations, single modes and full depth. — Both builds rejected 69/69 prompt folding edits and retained all clean reports. [T703](calibration/verification.md#t703-results).

## P453 — Rebuild representative assignments

**Progress** — **1/1 engine tasks complete** (T704). **P0**

- [x] **T704** *(DONE)* T703. Reuse the full official meta stack to compare each original layer with its archived representative, independently of cache ports. Reject all eight same-label reassignments and identify the layer. — Both builds localized all eight transfers to the edited original layer. [T704](calibration/verification.md#t704-results).

## P454 — Distinguish layers with identical attention labels

**Progress** — **1/1 engine tasks complete** (T705). **P0**

- [x] **T705** *(DONE)* T704. Exercise equal-count swaps and repeated non-contiguous schedules. Separate dense and routed FFNs, RoPE and window choices. Reject all five swaps including the four missed at baseline. Keep full-depth and homogeneous controls. — Both builds identified both indices in all five swaps and passed 610 tests. [T705](calibration/verification.md#t705-results).

## P455 — Bind archived evidence to original GraphIR

**Progress** — **1/1 engine tasks complete** (T706). **P0**

- [x] **T706** *(DONE)* T705. Pair a validated prefill and decode graph with the selected causal report by immutable source, model, versions, layer map and execution conditions. Reject duplicate modes, mixed sources and replaced graphs. Expose replay to callers without changing the portable schemas. — Both builds accepted all 69 pairs and rejected missing or duplicate modes. [T706](calibration/verification.md#t706-results).

## P456 — Check actual input and output precision

**Progress** — **1/1 engine tasks complete** (T707). **P0**

- [x] **T707** *(DONE)* T706. Use paired graphs to verify ordered port names, shapes and dtypes and trace precision. Preserve legitimate head promotion. Reject all 69 float64 prompt-logit substitutions per build and test decode and state ports. — All 69 dtype changes failed per build. Four BF16 traces with FP32 logits passed. [T707](calibration/verification.md#t707-results).

## P457 — Recompute operator coverage

**Progress** — **1/1 engine tasks complete** (T708). **P0**

- [x] **T708** *(DONE)* T707. Independently check the graph operations, repeats, static shapes and counter availability. Reject all 69 promotions from partial to complete. Require a positive complete control. Missing or opaque work stays unresolved. — Both builds rejected all 69 false promotions and matched two complete CPU controls. [T708](calibration/verification.md#t708-results).

## P458 — Reconcile trace and expanded counters

**Progress** — **1/1 engine tasks complete** (T709). **P0**

- [x] **T709** *(DONE)* T708. Recompute traced and expanded FLOPs and activation bytes from graph operators and ports. Test single-counter and coordinated changes, folded and full depth, causal prefill and decode. Keep partial MAC-based measurements separate from other arithmetic. — Both builds reconciled 138 graphs and rejected 69 edits per expanded counter. [T709](calibration/verification.md#t709-results).

## P459 — Verify sparse tables and optional subtotals

**Progress** — **1/1 engine tasks complete** (T710). **P0**

- [x] **T710** *(DONE)* T709. Compare sparse PLE counts with actual table ownership. Reject fabricated or inconsistent counts. Preserve v1 optional extensions without using them to offset deficits in the nine required buckets. Check Python and Rust readers. — Both builds rejected all 69 invented tables, accepted 69 optional subtotals and matched Qwen4. [T710](calibration/verification.md#t710-results).

## P460 — Separate declared and effective configuration

**Progress** — **1/1 engine tasks complete** (T711). **P1**

- [x] **T711** *(DONE)* T710. Compare raw declarations, official defaults and effective attributes independently on the pinned cohort. Localize mismatched aliases, missing declarations and unsupported fields. Preserve raw-source identity. — Both builds rejected 13 edits and 13 omissions while retaining all 69 originals. [T711](calibration/verification.md#t711-results).

## P461 — Bind audio and UMT5 defaults

**Progress** — **1/1 engine tasks complete** (T712). **P1**

- [x] **T712** *(DONE)* T711. Revisit Qwen2-Audio text width and depth and UMT5 raw versus effective digests. Pair original bytes with the same revision and official normalization. Test wrong bytes and absent raw data without crediting inferred declarations. — Both builds verified UMT5 raw and effective digests separately and confirmed Qwen2-Audio text at 4096 channels and 32 layers. [T712](calibration/verification.md#t712-results).

## P462 — Expand multimodal parent accounting

**Progress** — **1/1 engine tasks complete** (T713). **P1**

- [x] **T713** *(DONE)* T712. Reconcile Qwen2.5-VL and Omni parent, towers, projections and shared parameters with full meta objects. Test missing towers, duplicate ownership and omitted heads. Keep partial reports explicit. — Both builds rejected ten balanced transfers and five missing breakdowns. Partial tower reports retained unknown parent coverage. [T713](calibration/verification.md#t713-results).

## P463 — Trace visual and audio injection

**Progress** — **1/1 engine tasks complete** (T714). **P1**

- [x] **T714** *(DONE)* T713. Follow a visual and an audio path from encoder through projection and token placement to language outputs and cached continuation. Check padded examples and live swaps or dropped tokens against small independent CPU controls. — Both builds verified 14 audio measurements and localized four visual and audio token faults. [T714](calibration/verification.md#t714-results).

## P464 — Investigate remaining opaque operators

**Progress** — **1/1 engine tasks complete** (T715). **P1**

- [x] **T715** *(DONE)* T714. Recount the 75 T698 opaque sites per build. Rank by measurable contribution and add independently tested counts only where operator semantics and operands are known. Preserve exclusions and version differences. — Both builds recounted 75 opaque sites across 179 paths. All kernel FLOPs remain unknown. [T715](calibration/verification.md#t715-results).

## P465 — Measure actual expert routing

**Progress** — **1/1 engine tasks complete** (T716). **P1**

- [x] **T716** *(DONE)* T715. Compare top-k decisions, repeated expert selection, shared branches and per-batch unique work against a small independent reference. Distinguish per-token parameter slots from observed routing and conditional computation. — Both builds confirmed 42 assignments to nine experts versus three on repeated tokens. Matched eager matrix counters. [T716](calibration/verification.md#t716-results).

## P466 — Extend numerical precision coverage

**Progress** — **1/1 engine tasks complete** (T717). **P1**

- [x] **T717** *(DONE)* T716. Extend T700 beyond T5 to representative causal dense, routed and hybrid paths. Record actual precision and promotions. Freeze per-scope error bounds before independent holdouts and live fault controls. — Each build passed 513 held-out tensors with explicit positions. Bamba implicit decode positions remain conflicting. [T717](calibration/verification.md#t717-results).

## P467 — Stress cached generation boundaries

**Progress** — **1/1 engine tasks complete** (T718). **P1**

- [x] **T718** *(DONE)* T717. Compare multiple decode steps with full prefixes at context and window boundaries, unequal padded batches and row permutations. Verify cache growth, fixed state and position continuity separately. — Both builds matched 336 comparisons over unequal and reversed rows. Bamba greedy positions were continuous. [T718](calibration/verification.md#t718-results).

## P468 — Advance DeepSeek V4.1 Flash verification

**Progress** — **1/1 engine tasks complete** (T719). **P1**

- [x] **T719** *(DONE)* T718. Use pinned publisher inference equations and independent controls for Engram, compressed history, DSpark and vision handoffs. Record parent and kernel gaps separately. — Both builds rejected 320 missing cache fields and isolated wrong visual or draft handoffs. Parent and kernels remain unverified. [T719](calibration/verification.md#t719-results).

## P469 — Verify DeepSeek OCR generation paths

**Progress** — **1/1 engine tasks complete** (T720). **P1**

- [x] **T720** *(DONE)* T719. Check visual encoding, crop markers, projection, token injection and the generation head against the pinned OCR declaration. Distinguish OCR2 and cached continuation. — Both builds passed the pinned OCR replay and rejected 77 port removals and 260 missing observations each. Native execution remains unknown. [T720](calibration/verification.md#t720-results).

## P470 — Verify Unlimited SVG generation paths

**Progress** — **1/1 engine tasks complete** (T721). **P1**

- [x] **T721** *(DONE)* T720. Check the selected SVG class and high-resolution recipe independently of OCR. Verify visual slots, projection, head and continuation with a wrong-task control. — Both builds matched 20 graph checks per release and rejected OCR fallback, wrong projection and missing task evidence. Native SVG execution remains unknown. [T721](calibration/verification.md#t721-results).

## P471 — Test OpenELM full-model equivalence

**Progress** — **1/1 engine tasks complete** (T722). **P1**

- [x] **T722** *(DONE)* T721. Extend the nonuniform Apple schedule and unrotated stored-key checks through the full stack, final norm and head. Compare cached suffixes and rotated storage alternatives. — Both builds matched 204 FP32 and 153 rotated-cache comparisons and rejected all 376 graph edits. Original task execution remains unknown. [T722](calibration/verification.md#t722-results).

## P472 — Check xLSTM kernel equivalence

**Progress** — **1/1 engine tasks complete** (T723). **P1**

- [x] **T723** *(DONE)* T722. Compare the publisher-selected kernel with a CPU recurrence on padded multi-step batches when available. Record actual backend and state precision. Keep fallback and unavailable kernel results separate. — Both builds matched 16 padded CPU comparisons and rejected 48 handoff edits. Requested Triton execution was unavailable. [T723](calibration/verification.md#t723-results).

## P473 — Check Phi MoE task and long positions

**Progress** — **1/1 engine tasks complete** (T724). **P1**

- [x] **T724** *(DONE)* T723. Verify the exact declared class, LongRoPE boundaries, SparseMixer and logits cast. Test the built-in class separately and do not silently substitute it for the published task. — Both builds checked 160 meta handoffs and 32,776 synthetic routing pairs. LongRoPE, output dtype and exact task conflicts persist. [T724](calibration/verification.md#t724-results).

## P474 — Recheck native execution conflicts

**Progress** — **1/1 engine tasks complete** (T725). **P1**

- [x] **T725** *(DONE)* T724. Repeat T701 for RWKV batches two and three and Qwen2.5-VL video positions on unmodified pins and available upstream fixes. Keep isolated patch controls separate. — Native profiles remained 139/145 on lock and 141/145 on both sources. Isolated copies passed 145/145 each. [T725](calibration/verification.md#t725-results).

## P475 — Audit generative verification in both environments

**Progress** — **1/1 engine tasks complete** (T726). **P1**

- [x] **T726** *(DONE)* T725. Repeat T702, all new corruptions and restorations, numerical matrices and six exact-task probes. Audit 69/75 public coverage, 32 conformance reports, old and future readers, Python and Rust regression and the 19 reviewed warnings. Explain every delta. — Each build passed 3,549 Python and 93 Rust tests with 19 unchanged warnings. All 32 conformance reports matched and strict coverage remains 69/75. [T726](calibration/verification.md#t726-results).

## P476–P487 design and acceptance

At `b4a96bf`, [verify.coverage](src/llm_dag_tracer/verify.py) counts
distinct model, component and field comparisons. A one-field probe
returned one applicable and one compared for a match, a mismatch, and a
prefill match paired with a decode mismatch. The aggregate is correct
for comparison coverage. A reader still needs the result, scope and
evidence for each individual claim.

Generate a separate, versioned JSON audit from the planned cohorts,
validated reports and existing independent checks. Keep GraphIR, Model
Evidence, strict pass criteria and the current coverage API stable.
Start with a working configuration matrix in T729 and extend it in place.
Keep card mappings, site policy and private data downstream. Run offline
without weight payloads or remote model code.

### Matrix identity and decisions

- Plan cells before reading successful results. Identify a release by
  repository, revision and config digest with its origin. Key a cell by
  cohort case, release, build, original task, component or parent, field
  and applicable scope. Use stable layer or port identifiers where needed.
  Separate prefill, decode and generation. Record batch, input sizes,
  history, step, dtype, backend and position policy where relevant.
- List the fields expected for each task and component, with units,
  required evidence and applicability rules. Map every measurement in
  the current Model Evidence field table to a check or an explicit gap.
  Track declaration, effective value and runtime behavior separately.
  Preserve unknown optional extensions without granting verification.
- Retain typed expected and observed values, unit, original comparison
  status, reason, source kind, locator or JSON pointer, input digests
  and framework versions. Preserve conflicting values and provenance.
  Two derivations of one declaration count as one source.
- Require an independent match for `verified`. Keep `mismatch` and
  `conflict` distinct. Use `partial` for an identified subset with known
  gaps, `unknown` for missing proof, `unsupported` for an unavailable
  check and `not_applicable` only with evidence of inactivity. For the
  same claim retain contradictions even when another check matches.
  Reject invalid bindings before scoring. A model pass grants no field
  credit. An observed zero, a missing value and an inactive field differ.
- Publish status counts, excluded cases and reasons alongside every
  denominator. For each field group divide verified cells by planned
  cells less proven inapplicable cells and explicit cohort exclusions.
  Keep missing, unsupported, partial and conflicting cells in scope.
  Report an empty denominator as unavailable. Show comparison coverage
  separately. Require all applicable required cells to be verified before
  calling a particular profile complete.

### Baselines to reproduce per build

| Audit scope | Expected reconciliation | First task |
| --- | --- | --- |
| [Public releases](calibration/verification.md#t726-results) | 20 + 56 pins, one gated exclusion, 69/75 native passes, six unresolved | T727 |
| [Architecture audit](calibration/verification.md#t509-results) | (29 reference + 69 public components) × 17 fields = 1,666. Reconcile 1,061 declaration matches, 158 supplemental matches, 440 inactive and seven unknown | T729 |
| [Checkpoint audit](calibration/verification.md#t726-results) | 69 native captures with no header observations. Separate archive comparison gives 62 agreements, four discrepancies and three missing | T731 |
| [Numerical controls](calibration/verification.md#t725-results) | 139/145 on lock and 141/145 on source. Isolated patch copies each pass 145/145 | T735 |

Use the [field and source rules](docs/model-evidence-v1.md#field-and-source-matrix).
The 17 fields in [evidence_mutations](tests/evidence_mutations.py) and the
[declaration matrix](docs/model-evidence-v1.md#declaration-matrix) differ.
Keep their field lists and populations explicit. For each task first
demonstrate a failing case, then check a clean input, a single change,
missing evidence, restoration and an unaffected neighbor. Record the
commands and measured deltas in [verification.md](calibration/verification.md).

## P476 — Fix the model and component denominators

**Progress** — **1/1 engine tasks complete** (T727). **P0**

- [x] **T727** *(DONE)* T726. Enumerate both manifests with [load_pins](tests/generative_cohort.py) before joining reports. Preserve the gated Llama exclusion, all six original task failures with their actual stage per build, and every planned component. Track [reference fixtures](tests/test_upstream.py) separately, including reports with null model IDs. Reject duplicate cases and foreign revisions. Removing a passing report must expose a gap without shrinking the plan. — Both builds retained all 76 pins and 29 reference components with six native blockers and one exclusion. [T727](calibration/verification.md#t727-results).

## P477 — Define field identity and evidence decisions

**Progress** — **1/1 engine tasks complete** (T728). **P0**

- [x] **T728** *(DONE)* T727. Document the field list and JSON record. Map existing evidence states and verifier rows to the decisions above. Bind sources with the existing locks and most specific evidence pointers. Test zero, false, null, omitted legacy fields, aliases, incomparable scopes and conflicting observations. A matching prefill and mismatching decode must yield two independently addressable cells. — Both builds passed four tests including disagreement, zero, unknown and alias controls. [T728](calibration/verification.md#t728-results).

## P478 — Produce the first configuration matrix

**Progress** — **1/1 engine tasks complete** (T729). **P0**

- [x] **T729** *(DONE)* T728. Emit per-component JSON for the nine dimensions and eight semantic fields using original declarations, effective defaults and independent official module checks. Reconcile the 1,666 historical positions separately from unresolved releases and additional fields such as RoPE scaling. Locate five unknown context limits in public captures and two in reference fixtures. Reject tokenizer substitutions and keep declared, tested and maximum context distinct. — Each build reproduced 1,061 direct and 158 supplemental matches, 440 inactive fields and seven unknowns. [T729](calibration/verification.md#t729-results).

## P479 — Verify task, layer and parameter fields

**Progress** — **1/1 engine tasks complete** (T730). **P0**

- [x] **T730** *(DONE)* T729. Compare declared and resolved classes, original layer schedules, representatives, unique parameters, role counts, tied objects, buffers and active counts with full-depth meta inventories. Preserve parent projections, heads and cross-component sharing. Reconcile 2,770 layer labels and 28 tied versus 41 independent output pairs. Reject equal-total swaps and duplicated parent contributions. — Both builds checked 2,770 labels, 28 tied and 41 independent output pairs. [T730](calibration/verification.md#t730-results).

## P480 — Reconcile checkpoint fields independently

**Progress** — **1/1 engine tasks complete** (T731). **P0**

- [x] **T731** *(DONE)* T730. Join [checkpoint_cohort](tests/checkpoint_cohort.py) by exact release and digest. Separate shapes, storage dtype, tensor ranges, shard ownership and declared index bytes. Localize the R1, V3 and V3.2 size conflicts and SmolLM-135M dtype conflict. Preserve distinct reasons for missing RWKV, Nemotron Mini and dots.llm1.base evidence. A valid shape must survive a dtype-only conflict. — Both builds reproduced 62 agreements, three size conflicts, one dtype mismatch and three unavailable archives. [T731](calibration/verification.md#t731-results).

## P481 — Qualify graph paths and cache fields

**Progress** — **1/1 engine tasks complete** (T732). **P0**

- [x] **T732** *(DONE)* T731. Bind the 69 original graph pairs by exact bytes. Verify ordered I/O, shapes, dtypes, attention or recurrent paths, router policy, cache layout, per-layer growth and fixed state. Reproduce batch one with eight prompt tokens and one decode token at history 13. Reject swapped modes, altered history and missing ports. Preserve the single-row RWKV pass alongside failures at batches two and three. — Both builds checked 138 traces and 2,770 cache rates. RWKV retained two separate batch failures. [T732](calibration/verification.md#t732-results).

## P482 — Separate measured and partial computation

**Progress** — **1/1 engine tasks complete** (T733). **P0**

- [x] **T733** *(DONE)* T732. Record traced and expanded MAC-based work, other scalar operations, activation bytes, units and operator coverage per path. Separate theoretical expert slots from observed visits. Reconcile [operator_gaps](tests/operator_gaps.py) across 69 public and 32 reference reports, 108 prefill and 71 decode paths. Retain 75 opaque sites with unknown kernel FLOPs. Reject a false complete total. — Both builds recounted all 179 paths. All 75 opaque sites retain unknown FLOPs. [T733](calibration/verification.md#t733-results).

## P483 — Preserve evidence for all six unresolved tasks

**Progress** — **1/1 engine tasks complete** (T734). **P0**

- [x] **T734** *(DONE)* T733. Attach [T719–T724](calibration/verification.md#t719-results) evidence by exact release and checked field. Cover V4.1 Flash parent and kernel gaps, OCR and Unlimited SVG vision and continuation, OpenELM layer and cache schedules, xLSTM CPU versus Triton and Phi MoE class and position conflicts. Reject OCR/SVG cross-use and fallback promotion. All six must retain their native blockers while independent matches remain visible. — Six native blockers remain. Both builds separated local checks, unexecuted kernels and nine Phi differences. [T734](calibration/verification.md#t734-results).

## P484 — Bind numerical results to tested profiles

**Progress** — **1/1 engine tasks complete** (T735). **P1**

- [x] **T735** *(DONE)* T734. Record reference, seed, precision, tolerance, actual error and tested steps when available. Keep synthetic family controls, release-specific probes, patched copies and native runs in separate groups. Reconcile T725 and separately replay T714–T724 controls. Show RWKV batch, Qwen2.5-VL version and Bamba implicit versus explicit position differences. Reject transferring synthetic success to trained logits. — Both builds reproduced T725 and passed 866 separate controls each. Implicit Bamba calls still conflict. [T735](calibration/verification.md#t735-results).

## P485 — Expose reproducible model and field views

**Progress** — **1/1 engine tasks complete** (T736). **P1**

- [x] **T736** *(DONE)* T735. Document one offline command to generate deterministic JSON and inspect a release, field, profile or unresolved reason. Derive both model and field summaries from the same cells. Reconcile totals across views, cover empty and all-inactive selections, and fail explicit required-field checks on missing evidence. Include a mixed-result example with links back to the exact observations. — Both builds reconciled four views. SmolLM shapes passed and required storage dtype failed. [T736](calibration/verification.md#t736-results).

## P486 — Detect lost evidence and changed verdicts

**Progress** — **1/1 engine tasks complete** (T737). **P1**

- [x] **T737** *(DONE)* T736. Compare matrices by stable keys using the existing [drift checks](tests/evidence_drift.py) where applicable. Detect removed releases, fields, sources and modes, changed values or status, and unjustified exclusions. Report build and revision differences explicitly. Fail on unexplained regressions even when aggregate counts match. Reordering inputs and restoring the original must recover the baseline. — Reordering and restoration passed. An equal-count verdict swap failed on exactly two SmolLM cells. [T737](calibration/verification.md#t737-results).

## P487 — Audit both builds and publish reproduction steps

**Progress** — **1/1 engine tasks complete** (T738). **P1**

- [x] **T738** *(DONE)* T737. Rebuild from clean offline inputs on the locked and pinned source environments. Repeat T726, reconcile all populations above and independently recount each status from emitted cells. Check deterministic reruns within each build, explain cross-build deltas, exercise tampering and restoration, and run Python, Rust and reader compatibility gates. List remaining gaps by release, field, cause and evidence needed to resolve them. — Both builds verified 5,248/6,306 applicable public cells with 69/75 native passes. All 3,573 test IDs matched per build. [T738](calibration/verification.md#t738-results).

## P488–P506 design and acceptance

### Which 538 checks?

At `f9380af`, [T738](calibration/verification.md#t738-results) has 69 native
passes. Each build has 5,995 cells for them, 312 inactive, 5,683 applicable,
5,145 verified and **538 open**. The same 538 identities occur on both builds.
Track both verdicts for each identity. These are field checks, including
execution profiles. None is a count of individual trained weights.

| Baseline outcome | Fields | Checks | Tasks |
| --- | --- | ---: | --- |
| Mismatch | RWKV logits by batch, SmolLM storage dtype | 2 + 1 | T740–T741 |
| Conflict | DeepSeek index bytes | 3 | T742 |
| Unknown | RoPE scaling, context limit | 62 + 5 | T743–T748 |
| Unknown | Three archives × five fields | 15 | T749–T750 |
| Unknown | Opaque work on 18 pairs of paths | 36 | T751–T752 |
| Partial | Traced products, expanded products, explicit scalar work | 138 × 3 | T753–T756 |

Keep the other 520 open public cells on the six native blockers visible
in the 75-model audit. Keep the gated exclusion, references and synthetic
numerics separate. Do not borrow passes from patched copies, other pins,
sibling models or downstream cards. Work offline with the pinned official
implementations, meta graphs and header metadata. Avoid weight payloads
and remote code. Keep the public contracts and strict criteria stable.

### Per-model worklist

Use the full revision, raw config digest and original task from the
[first](tests/fixtures/generative-pins.json) and
[expansion](tests/fixtures/generative-expansion.json) manifests. Short
revisions below are display labels. Freeze these row numbers and the
initial counts. Each row owns the following independent checks on `text`.

- **Every row** has six partial cells. Check `compute.traced_flops` (T753),
  `compute.full_flops` (T754) and `compute.scalar_flops` separately for
  prefill (batch 1, length 8, history 0) and decode (batch 1, length 1,
  history 13) at the listed dtype. Scalar distinguishes explicit subtotals
  without a recorded condition (T755) from Softplus or mask branches (T756).
- **Opaque** adds `compute.opaque_flops` once per mode for topk (T751)
  or mixed operators (T752). Several sites on one path share one cell.
- **RoPE** adds one `architecture.rope_scaling` check. YaRN maps to T743,
  explicit null to T744, omitted to T745, an effective partial rotary
  factor to T746 and no effective parameters to T747. These describe inputs.
  A dash means no open check in that column.
- **Other** maps context to `architecture.max_position_embeddings` (T748)
  and logits to `runtime.logits_shape` (T740) at batches 2 and 3 on meta,
  `torch.float32`, decode length 1 and history 13. Checkpoint dtype (T741)
  and index (T742) mean `storage_dtype` and `index_total_size`. Archive ×5
  includes both plus `tensor_shapes`, `storage_bytes` and `shard_ownership`
  (T749–T750). All checkpoint cells use the archive profile.

| Row | Model @ revision | Dtype | RoPE | Other | Opaque | Scalar | Open |
| ---: | --- | --- | --- | --- | --- | --- | ---: |
| 01 | `allenai/OLMo-1B-hf@aee7752d` | FP32 | null | — | — | explicit | 7 |
| 02 | `allenai/OLMo-2-1124-13B@3fefddc1` | FP32 | null | — | — | explicit | 7 |
| 03 | `allenai/OLMo-2-1124-7B@7df9a825` | FP32 | null | — | — | explicit | 7 |
| 04 | `allenai/Olmo-3-1025-7B@a81bae42` | BF16 | YaRN | — | — | explicit | 7 |
| 05 | `allenai/OLMoE-1B-7B-0924@6d84c485` | BF16 | null | — | topk | explicit | 9 |
| 06 | `bigcode/starcoder2-15b@46d44742` | FP32 | omitted | — | — | explicit | 7 |
| 07 | `bigcode/starcoder2-3b@733247c5` | FP32 | omitted | — | — | explicit | 7 |
| 08 | `bigcode/starcoder2-7b@bb9afde7` | BF16 | omitted | — | — | explicit | 7 |
| 09 | `deepseek-ai/DeepSeek-R1@56d4cbbb` | BF16 | — | index | topk | explicit | 9 |
| 10 | `deepseek-ai/DeepSeek-R1-Distill-Llama-8B@6a6f4aa4` | BF16 | — | — | — | explicit | 6 |
| 11 | `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B@ad9f0ae0` | BF16 | omitted | — | — | explicit | 7 |
| 12 | `deepseek-ai/DeepSeek-V2@4461458f` | BF16 | — | — | topk | explicit | 8 |
| 13 | `deepseek-ai/DeepSeek-V2-Lite@604d5664` | BF16 | — | — | topk | explicit | 8 |
| 14 | `deepseek-ai/DeepSeek-V3@e815299b` | BF16 | — | index | topk | explicit | 9 |
| 15 | `deepseek-ai/DeepSeek-V3.2@a7e62ac0` | BF16 | — | index | mixed | mask | 9 |
| 16 | `HuggingFaceTB/SmolLM-135M@1d461723` | BF16 | null | dtype | — | explicit | 8 |
| 17 | `HuggingFaceTB/SmolLM2-1.7B-Instruct@31b70e2e` | BF16 | null | — | — | explicit | 7 |
| 18 | `HuggingFaceTB/SmolLM2-360M@f8027fd0` | BF16 | null | — | — | explicit | 7 |
| 19 | `HuggingFaceTB/SmolLM3-3B@fcdab600` | BF16 | null | — | — | explicit | 7 |
| 20 | `ibm-ai-platform/Bamba-9B@50ec8766` | FP32 | partial | — | — | softplus | 7 |
| 21 | `ibm-granite/granite-3.0-1b-a400m-base@d91cbed8` | FP32 | null | — | topk | explicit | 9 |
| 22 | `ibm-granite/granite-3.1-2b-instruct@bbc2aed5` | BF16 | null | — | — | explicit | 7 |
| 23 | `ibm-granite/granite-3.1-8b-instruct@4009206d` | BF16 | null | — | — | explicit | 7 |
| 24 | `ibm-granite/granite-4.0-h-micro@d5f01a3e` | BF16 | null | — | — | softplus | 7 |
| 25 | `ibm-granite/granite-4.0-h-tiny@791e0d3d` | BF16 | null | — | topk | softplus | 9 |
| 26 | `LiquidAI/LFM2-1.2B@40f3da0d` | BF16 | omitted | — | — | explicit | 7 |
| 27 | `LiquidAI/LFM2-2.6B@36ed799f` | BF16 | omitted | — | — | explicit | 7 |
| 28 | `LiquidAI/LFM2-350M@f37d3f5c` | BF16 | omitted | — | — | explicit | 7 |
| 29 | `LiquidAI/LFM2-8B-A1B@7ed1404f` | BF16 | omitted | — | topk | explicit | 9 |
| 30 | `microsoft/phi-1_5@77aa61ee` | FP16 | partial | — | — | explicit | 7 |
| 31 | `microsoft/Phi-3-medium-4k-instruct@48d87cd5` | BF16 | partial | — | — | explicit | 7 |
| 32 | `microsoft/phi-4@2db69c1c` | BF16 | partial | — | — | explicit | 7 |
| 33 | `microsoft/Phi-4-mini-instruct@cfbefacb` | BF16 | — | — | — | explicit | 6 |
| 34 | `mistralai/Mistral-7B-Instruct-v0.3@c170c708` | BF16 | omitted | — | — | explicit | 7 |
| 35 | `mistralai/Mistral-Nemo-Base-2407@a4477a2f` | BF16 | omitted | — | — | explicit | 7 |
| 36 | `mistralai/Mistral-Small-24B-Base-2501@b0a2e4ed` | BF16 | omitted | — | — | explicit | 7 |
| 37 | `mistralai/Mixtral-8x22B-v0.1@e1cd34ff` | BF16 | omitted | — | topk | explicit | 9 |
| 38 | `mistralai/Mixtral-8x7B-Instruct-v0.1@602298b3` | BF16 | omitted | — | topk | explicit | 9 |
| 39 | `nvidia/Nemotron-Mini-4B-Instruct@791833e9` | BF16 | partial | archive ×5 | — | explicit | 12 |
| 40 | `nvidia/NVIDIA-Nemotron-Nano-9B-v2@6533e8de` | BF16 | no params | — | — | softplus | 7 |
| 41 | `Qwen/Qwen1.5-MoE-A2.7B@1a758c50` | BF16 | omitted | — | topk | explicit | 9 |
| 42 | `Qwen/Qwen2-7B@453ed157` | BF16 | omitted | — | — | explicit | 7 |
| 43 | `Qwen/Qwen2.5-1.5B-Instruct@989aa798` | BF16 | omitted | — | — | explicit | 7 |
| 44 | `Qwen/Qwen2.5-14B-Instruct@cf98f3b3` | BF16 | omitted | — | — | explicit | 7 |
| 45 | `Qwen/Qwen2.5-32B@1818d358` | BF16 | omitted | — | — | explicit | 7 |
| 46 | `Qwen/Qwen2.5-3B@3aab1f19` | BF16 | omitted | — | — | explicit | 7 |
| 47 | `Qwen/Qwen2.5-72B-Instruct@495f3936` | BF16 | omitted | — | — | explicit | 7 |
| 48 | `Qwen/Qwen2.5-7B-Instruct@a09a3545` | BF16 | omitted | — | — | explicit | 7 |
| 49 | `Qwen/Qwen3-0.6B@c1899de2` | BF16 | null | — | — | explicit | 7 |
| 50 | `Qwen/Qwen3-1.7B@70d244cc` | BF16 | null | — | — | explicit | 7 |
| 51 | `Qwen/Qwen3-14B@40c06982` | BF16 | null | — | — | explicit | 7 |
| 52 | `Qwen/Qwen3-235B-A22B@8efa6172` | BF16 | null | — | topk | explicit | 9 |
| 53 | `Qwen/Qwen3-30B-A3B@ad44e777` | BF16 | null | — | topk | explicit | 9 |
| 54 | `Qwen/Qwen3-32B@9216db57` | BF16 | null | — | — | explicit | 7 |
| 55 | `Qwen/Qwen3-4B@1cfa9a72` | BF16 | null | — | — | explicit | 7 |
| 56 | `Qwen/Qwen3-Coder-30B-A3B-Instruct@b2cff646` | BF16 | null | — | topk | explicit | 9 |
| 57 | `Qwen/Qwen3-Coder-480B-A35B-Instruct@9d90cf8f` | BF16 | null | — | topk | explicit | 9 |
| 58 | `Qwen/Qwen3-Next-80B-A3B-Instruct@9c7f2fbe` | BF16 | partial | — | topk | softplus | 9 |
| 59 | `rednote-hilab/dots.llm1.base@da55f63a` | BF16 | null | archive ×5 | topk | explicit | 14 |
| 60 | `RWKV/rwkv-4-169m-pile@46bdc280` | FP32 | no params | archive ×5, logits ×2 | — | explicit | 14 |
| 61 | `state-spaces/mamba-1.4b-hf@6e46eae6` | FP32 | no params | context | — | softplus | 8 |
| 62 | `state-spaces/mamba-2.8b-hf@96c48e02` | FP32 | no params | context | — | softplus | 8 |
| 63 | `state-spaces/mamba-370m-hf@b519127f` | FP32 | no params | context | — | softplus | 8 |
| 64 | `state-spaces/mamba-790m-hf@9822dd4b` | FP32 | no params | context | — | softplus | 8 |
| 65 | `tiiuae/falcon-40b@05ab2ee8` | BF16 | omitted | — | — | explicit | 7 |
| 66 | `tiiuae/falcon-mamba-7b@080ad94b` | BF16 | no params | context | — | softplus | 8 |
| 67 | `tiiuae/Falcon3-1B-Base@cb37ef35` | BF16 | null | — | — | explicit | 7 |
| 68 | `TinyLlama/TinyLlama-1.1B-Chat-v1.0@fe8a4ea1` | BF16 | null | — | — | explicit | 7 |
| 69 | `Zyphra/Zamba-7B-v1@b8c9e7ed` | BF16 | no params | — | — | softplus | 7 |

Row 60 therefore has six partial checks, one RoPE question, five missing
archive fields and two shape mismatches. A passing batch 1 cannot clear
either mismatching batch. Row 10 still has six partial checks.

### How to work one cell

1. Start from the table, even when the new run omits a report. Within
   each task process rows in order and keep separate results per mode.
   Bind both [T738 builds](calibration/verification.md#t738-results) to
   their own reports and graph or header digests. Use the existing
   [queries](README.md#per-release-field-verification) to inspect the
   original comparison. For example, use the full revision for row 60.

   ```sh
   PYTHONPATH=tests:src python tests/matrix_report.py "$ROOT/matrix.json" \
     --cohort public --model RWKV/rwkv-4-169m-pile \
     --revision 46bdc280eb97b6141d5d51a935e0c4870ecaefcc \
     --component text --group runtime --field logits_shape \
     --profile '{"mode":"decode","batch_size":2}' --details \
     --require-field runtime.logits_shape
   ```

   Expect exit 1 for batch 2 on the baseline and 0 for batch 1. Always
   check membership and counts first. A field filter alone can miss a
   deleted profile when a sibling still passes.
2. Record release, task, component, group, field, complete profile, build,
   source digest and pointer, expected and observed typed values, units,
   reason, old and new verdicts. Compare declarations, defaults, effective
   config, execution and archive evidence within their own scope. Check
   all subkeys, layer indices, tensor names or sites behind an aggregate.
3. First demonstrate the failure. Then replay a clean control, one
   plausible mutation, missing evidence, restoration and a neighboring
   release. Keep a mismatch or conflict until the exact claim is resolved.
   Require positive proof to mark inactivity. Keep unobservable work open.
4. For each task record commands, affected row IDs and remaining blockers
   in [verification.md](calibration/verification.md). Compare complete
   matrices with [matrix_delta](tests/evidence_drift.py). Reject lost,
   duplicate, substituted or unexplained changes even at equal totals.
   Report verified gains, proven inactivity, unresolved checks and new
   regressions separately per build. A completed investigation may leave
   a cell open. Never lower the denominator silently.

## P488 — Reconcile the 69 releases before changing verdicts

**Progress** — **1/1 engine tasks complete** (T739). **P0**

- [x] **T739** *(DONE)* T738. Expand this worklist against both pinned matrices. Check each full key, profile, status and reason exactly once, verify capture digests and recount the recorded products from the graph nodes. A dropped decode, duplicate row or swapped verdict with unchanged totals must fail. Record the initial partition and a reproducible key check. — Both builds reproduced the same 538 keys and rejected all three edits. All 138 paths per build matched the recorded subtotals. No field verdict changed. [T739](calibration/verification.md#t739-results).

## P489 — Recheck RWKV cached batches

**Progress** — **1/1 engine tasks complete** (T740). **P0**

- [x] **T740** *(DONE)* T739. Row 60, two mismatches. Reproduce `[B,B,50277]` versus `[B,1,50277]` at B=2 and 3 with [runtime_cells](tests/verification_matrix.py). Locate the first expanded state or port and check every row against isolated continuation, including permutations. Keep B=1 green and patched CPU controls separate. Require the unmodified pinned task to pass before promotion. — Both builds rejected missing state and retained the two native shape mismatches. Every CPU permutation matched on isolated patch copies. [T740](calibration/verification.md#t740-results).

## P490 — Check SmolLM storage precision per tensor

**Progress** — **1/1 engine tasks complete** (T741). **P0**

- [x] **T741** *(DONE)* T739. Row 16, one mismatch. In [pair_checkpoint](tests/checkpoint_cohort.py) trace all 272 names, shapes, offsets and FP32 byte widths back to the original single-file header. Distinguish the BF16 configuration from actual storage and runtime dtype. Change one late tensor and remove the declaration separately. Preserve shape and byte verdicts. Require publisher evidence to reinterpret the declaration. — All 272 ranges matched FP32 storage. The BF16 mismatch remains. Both builds detected a changed last tensor and kept all 66 archived verdict sets. [T741](calibration/verification.md#t741-results).

## P491 — Reconcile DeepSeek index sizes independently

**Progress** — **1/1 engine tasks complete** (T742). **P0**

- [x] **T742** *(DONE)* T739. Rows 09, 14, 15, three conflicts. Bind each index and all 163 shard headers per release. Recount contiguous data ranges by tensor, including FP8 scales, routers and MTP. Compare physical bytes with `metadata.total_size` and the separate two-bytes-per-element calculation. Delete a shard or alter only the index. Preserve the conflict if the publisher's byte claim still differs. — Recounted 489 shard headers per build. All three index totals equal two bytes per element and conflict with the actual mixed-width ranges. V2-Lite stayed green. [T742](calibration/verification.md#t742-results).

## P492 — Bind OLMo 3 YaRN to its declared layers

**Progress** — **1/1 engine tasks complete** (T743). **P0**

- [x] **T743** *(DONE)* T739. Row 04, one unknown. Reproduce `missing_rope_setting` in [_rope_rows](src/llm_dag_tracer/verify.py). Follow the pinned Olmo3Config conversion of flat `rope_scaling` into `full_attention`. Compare all six keys, theta and the 8 full versus 24 sliding layers against both graphs. Swap groups, remove one key, alter the factor and test conflicting aliases. Keep sliding defaults and row 03 independent. Avoid a generic nested fallback. — Both full matrices changed only row 04 from unknown to verified. Native passes now have 5,146 verified, 312 inactive and 537 open cells. [T743](calibration/verification.md#t743-results).

## P493 — Check explicit null rotary declarations

**Progress** — **1/1 engine tasks complete** (T744). **P1**

- [x] **T744** *(DONE)* T743. The 25 null rows each need one check. Preserve null, inspect official defaults and each active layer's frequency construction, dimensions and position handling on both paths. Compare against a tiny independent phase reference. Test an injected scale with the same base. Record a scoped effective result without inventing a publisher declaration. — Both builds confirmed 23 default grids and two inactive Granite hybrid settings. The 25 null declarations remain explicit. 512 checks remain open. [T744](calibration/verification.md#t744-results).

## P494 — Check omitted scaling with ordinary rotary parameters

**Progress** — **1/1 engine tasks complete** (T745). **P1**

- [x] **T745** *(DONE)* T744. The 22 omitted rows each need one check. Require the exact task defaults and observed rotary use, including Falcon and the three StarCoder2 variants. Test a missing base, a changed base and an alternate schedule. Do not infer inactivity from an absent key or a short prompt. — All 22 effective defaults matched on both builds. Falcon and StarCoder2 rejected all 24 base and schedule mutations per build. 490 checks remain open. [T745](calibration/verification.md#t745-results).

## P495 — Verify partial rotation per layer

**Progress** — **1/1 engine tasks complete** (T746). **P1**

- [x] **T746** *(DONE)* T744. Rows 20, 30, 31, 32, 39, 58, six checks. Separate the four null and two omitted declarations. Resolve the rotated width from the effective fraction, head dimensions and layer kind. Check the rotated channels and untouched suffix with an independent reference. Reject a changed fraction or swapped suffix even at identical shape. — Both builds verified all six widths on both paths. The complex reference matched and all 24 shifted tails and 12 altered fractions failed per build. 484 checks remain open. [T746](calibration/verification.md#t746-results).

## P496 — Prove rotary inactivity where possible

**Progress** — **1/1 engine tasks complete** (T747). **P1**

- [x] **T747** *(DONE)* T743. Rows 40, 60–64, 66, 69, eight checks. Inspect the full official modules, alternate attention branches and graph positions when `rope_parameters` is absent. Prove inactivity for every applicable layer or retain unknown. A hidden rotary path and a missing graph must prevent an unsupported exemption. — All eight settings are inactive. Both complete replays changed only the 62 intended scaling verdicts against T738. 52 were verified and 10 inactive. 476 checks remain open. [T747](calibration/verification.md#t747-results).

## P497 — Separate context limits from tested lengths

**Progress** — **1/1 engine tasks complete** (T748). **P1**

- [x] **T748** *(DONE)* T739. Rows 61–64 and 66, five checks. Inspect pinned Mamba and Falcon Mamba declarations, official defaults and any enforced position bound. Use a declared bound or prove field inactivity. Test a tokenizer sentinel, an invented finite maximum and a boundary case. A successful long sequence gives only a lower bound. — All five limits remain unknown. Both installations rejected 30 invented limits and distinguished default generation lengths from forward behavior. 476 checks remain open. [T748](calibration/verification.md#t748-results).

## P498 — Audit the incomplete dots index

**Progress** — **1/1 engine tasks complete** (T749). **P1**

- [x] **T749** *(DONE)* T739. Row 59, five checks. Use [the exact archive revision](tests/checkpoint_cohort.py) to distinguish the declared shard list from available headers. Check each shape, dtype, byte range, shard owner and index total independently. Rehearse a missing late shard, duplicate owner and restored complete control. Keep absent evidence open and name the missing files. — The pinned 15-file listing lacks every one of 67 indexed shards. The unrelated standalone header and another release cannot close any of the five checks. 476 remain open. [T749](calibration/verification.md#t749-results).

## P499 — Audit releases without safetensors

**Progress** — **1/1 engine tasks complete** (T750). **P1**

- [x] **T750** *(DONE)* T739. Rows 39 and 60, five checks each. Recheck pinned file inventories and independently verifiable metadata for each field. Reject a different revision, converted mirror or meta tensor as proof of stored bytes. Keep `no_safetensors` explicit. Require direct evidence of the storage format before claiming index inactivity. — The 11 and eight listed files have no Safetensors. All ten storage fields stay unknown, including index applicability. Both builds passed 198 tests. 476 checks remain open. [T750](calibration/verification.md#t750-results).

## P500 — Bound top-k kernel work

**Progress** — **1/1 engine tasks complete** (T751). **P1**

- [x] **T751** *(DONE)* T739. The 17 topk rows contribute 34 profiles. Reconcile every selector site in [operator_gaps](tests/operator_gaps.py) against layer multiplicity, token count, candidates, selected pairs and observed routes where available. Exercise ties, repeated choices and a lost selector. Keep comparisons, transfers and floating-point work separate. Only an independently counted implementation can settle opaque FLOPs. — Both builds reproduced 54 top-k sites and rejected 108 omissions or repeat edits on the 34 pure routing paths. All 34 kernel costs remain unknown. 476 original checks remain open. [T751](calibration/verification.md#t751-results).

## P501 — Separate DeepSeek V3.2 mixed kernels

**Progress** — **1/1 engine tasks complete** (T752). **P1**

- [x] **T752** *(DONE)* T751. Row 15 contributes two profiles. Locate top-k and searchsorted on both paths and the indexed write on decode. Verify index boundaries, duplicate writes, namespace changes and downstream consumers against a CPU reference. Reconcile 64 top-k, four searchsorted and two indexed-write nodes across all 36 profiles. Do not convert node count or logical bytes into FLOPs. — Both builds rejected 46 altered indexer sites or consumer edges. All 64 top-k, four searchsorted and two indexed-write calls are accounted for. FLOPs stay unknown and 476 checks remain open. [T752](calibration/verification.md#t752-results).

## P502 — Recompute traced products

**Progress** — **1/1 engine tasks complete** (T753). **P1**

- [x] **T753** *(DONE)* T739. For all 138 profiles independently derive product counts from operand axes and operator semantics, then compare [graph_totals](src/llm_dag_tracer/arithmetic.py), the original report and the matrix. Use CPU counters for representative shapes and test a silent zero, bad contraction and missing operator. Preserve the v1 two-FLOPs-per-MAC convention and explicit coverage limits. — All 4,095 traced products per build matched PyTorch on 138 profiles. Each build rejected or withheld credit for 414 mutations. Subtotals remain partial and 476 checks remain open. [T753](calibration/verification.md#t753-results).

## P503 — Check expansion against full depth

**Progress** — **1/1 engine tasks complete** (T754). **P1**

- [x] **T754** *(DONE)* T753. For the same 138 profiles compare expanded work with original layer indices, parameter ownership and independently constructed full-depth schedules. Separate attention, recurrent, dense, routed, shared and once-only operations. Mutate one repeat and compensate on another layer. Reject double counting, including embeddings and the output head. Keep route bounds distinct from observations. — Both builds matched 48,466 expanded products on 138 paths and rejected 584 mutations each. Full totals remain partial and 476 checks remain open. [T754](calibration/verification.md#t754-results).

## P504 — Reconcile scalar subtotals without recorded branches

**Progress** — **1/1 engine tasks complete** (T755). **P1**

- [x] **T755** *(DONE)* T753. The 57 explicit rows contribute 114 profiles. Count normalization, activation, rotary, residual and attention arithmetic from independent formulas. Split fused SDPA, transcendental functions and comparisons. Trace any omitted operations and reject duplicate bias or fused work. Check for unrecorded branches before claiming completeness. — Both builds matched 8,705 explicit and 126 fused sites on 114 paths. All 572 mutations per build failed. The 476 open checks include these partial subtotals. [T755](calibration/verification.md#t755-results).

## P505 — Measure conditional arithmetic separately

**Progress** — **1/1 engine tasks complete** (T756). **P1**

- [x] **T756** *(DONE)* T755. For the 22 Softplus and two binary-mask profiles check both branches, threshold equality and missing inputs with small CPU references. Compare bounds and branch-independent work separately. Keep value-dependent counts unresolved on meta inputs. Never substitute a synthetic branch mix for a release observation. — Both builds matched 1,176 Softplus and 122 floating scatter-add calls. All 384 mutations per build failed. The 24 conditional paths remain partial among 476 open checks. [T756](calibration/verification.md#t756-results).

## P506 — Rebuild and account for every original cell

**Progress** — **1/1 engine tasks complete** (T757). **P1**

- [x] **T757** *(DONE)* T740–T756. Repeat [T738](calibration/verification.md#t738-results) twice per build from clean captures. Reconcile each of the 538 starting keys into verified, proven inactive or still open with its reason and next evidence. List new gaps separately. Recheck the prior 5,145 verified cells and 312 inactive decisions, the six blockers and all control populations. Test omission, equal-count substitution, stale provenance and restoration. Repeat the Python, Rust, reader and drift gates. Report the remaining work per model and field, including any build difference. — Each build reproduced both runs with zero drift. All 538 keys were reconciled and 3,608 tests passed per build. The six native blockers still have 520 additional open fields. [T757](calibration/verification.md#t757-results).

## P507–P522 design and acceptance

### Baseline and scope

Keep the [69 release identities and row numbers](#per-model-worklist) and
the [T757 results](calibration/verification.md#t757-results) fixed per build.
At `e9ec719`, 5,197 of 5,673 applicable cells verified (91.61%) and 322
were inactive. Outside compute, 4,645 of 4,671 verified (99.44%).
The 18 architecture fields cover a subset of inference settings. The
standard requests use batch 1, eight prefill tokens and a separate
one-token decode with 13 cached tokens. Record new fields and profiles
alongside this baseline so adding a test cannot erase a prior gap.

| Open at T757 | Cells | Follow-up |
| --- | ---: | --- |
| Traced, full-depth and scalar FLOPs | 138 each | T770–T772 |
| Opaque kernel work on 18 releases | 36 | T770–T772 |
| Context limits on rows 61–64 and 66 | 5 | T767 |
| Missing storage inventories on rows 39, 59 and 60 | 15 | T768 |
| RWKV decode at batches 2 and 3 on row 60 | 2 | T763 |
| SmolLM precision on row 16 and DeepSeek index bytes on rows 09, 14 and 15 | 1 + 3 | T768 |

For each task follow [the cell audit procedure](#how-to-work-one-cell).
First reproduce the failure or missing observation. Check a clean input,
one changed value, missing evidence, restoration and an adjacent release.
Keep evidence tied to the revision, config digest, component, task, full
request, framework build and source pointer. Use local official models,
meta graphs and pinned metadata offline. Keep synthetic inputs, patched
copies and other releases separate. Avoid weight downloads and remote code.

Start in the existing [matrix producer](tests/verification_matrix.py) and
[reader](tests/matrix_report.py). Reuse the framework and graph checks.
Keep the public contracts stable. If an observation needs a contract
change, verify Python, Rust, old reports and downstream readers together.
Record commands, affected rows, unavailable evidence and build differences
in [verification.md](calibration/verification.md).

## P507 — Recheck values in standalone field queries

**Progress** — **1/1 engine tasks complete** (T758). **P0**

- [x] **T758** *(DONE)* T757. Increment only the observed `hidden_size` in copies of all 69 cases. Without a baseline the reader currently accepts all 69 stale match labels on each build. Recheck values, types, units and required sources under the producer's comparison rules. Reject contradictory verdicts, including nested values and boolean versus integer substitutions. Keep valid numeric base and epsilon comparisons. Require a nonzero CLI exit with the affected cell identified and zero after restoration. — Both builds rejected all 69 stale matches and accepted all restorations. The archived counts are unchanged. [T758](calibration/verification.md#t758-results).

## P508 — Require unique cells and complete request coverage

**Progress** — **1/1 engine tasks complete** (T759). **P0**

- [x] **T759** *(DONE)* T758. Reproduce duplicate `hidden_size` rows and deleted decode `trace.seq_len` rows. Both edits currently pass standalone field requirements. Reject duplicate identities and compare required profiles against the planned requests independently of surviving observations. Cover same-count swaps, missing sources and an empty selection. An explicit prefill query must still pass when only decode is missing. Keep decode-only cache checks and single-mode references valid. — Both builds rejected all 69 duplicates, deletions and cache substitutions per mutation. All scoped prefill and cache controls passed. [T759](calibration/verification.md#t759-results).

## P509 — Inventory raw configuration fields per release

**Progress** — **1/1 engine tasks complete** (T760). **P0**

- [x] **T760** *(DONE)* T759. Bind all 69 original configs to their pins. Enumerate nested paths, aliases, explicit nulls and values by type. Map each path to its existing direct or indirect checks, an uncovered inference claim, or a documented exclusion. Include applicable defaults omitted from the file separately. Report per-model denominators and unmapped keys. Adding an unfamiliar key or dropping a nested field must be visible even if the 18 architecture verdicts stay fixed. — Both builds mapped 2,526 raw leaves with 767 uncovered, no unmapped keys and 681 omitted constructor defaults reported separately. [T760](calibration/verification.md#t760-results).

## P510 — Distinguish declarations, defaults and observed behavior

**Progress** — **1/1 engine tasks complete** (T761). **P0**

- [x] **T761** *(DONE)* T760. For each applicable setting retain the raw declaration, framework default, effective value, request override, observation and scoped verdict. Check all 69 `use_cache` declarations and 34 `sliding_window` entries. On row 19 compare default, false and true with the same explicit 4-D mask. Record unsupported meta mask paths separately. On row 48 verify that the declared 131,072 window is disabled. A missing observation cannot prove inactivity. — 207 main requests and 34 window checks passed on each build. Five additional SmolLM3 mask probes stay unsupported. [T761](calibration/verification.md#t761-results).

## P511 — Measure cache growth across sliding windows

**Progress** — **1/1 engine tasks complete** (T762). **P0**

- [x] **T762** *(DONE)* T761. Measure retained K/V bytes before and after one token at histories 13, W−2, W−1, W and W+1 within the configured limit. Compare each layer against independent head, width, dtype and retention calculations. Reproduce row 04's change from 512 to 128 KiB per step and zero growth after saturation on rows 06–08 and 31. On row 33 check up to 131,072 tokens and leave the 262,144 window boundary untested. Reject an off-by-one eviction and a swapped layer type. Keep logical bytes separate from device allocation. — Both builds matched on 28 profiles and 966 layer transitions. Five saturation boundaries verified. Row 33 stays outside the configured limit. [T762](calibration/verification.md#t762-results).

## P512 — Verify batched and consecutive decode

**Progress** — **1/1 engine tasks complete** (T763). **P0**

- [x] **T763** *(DONE)* T762. For rows 01–69 plan batches 1, 2 and 3 with two prefix lengths and at least two successive decode steps. Check logits shapes, cache owners, positions, dtypes and growth after each handoff. Record unsupported combinations. Use small CPU controls for row permutations, padding and isolated full-prefix comparisons. Preserve both row 60 mismatches until native continuation and state agree. Test dropped state and a reused stale cache. — Both builds reproduced 320 verified, 90 partial and four RWKV mismatches across 414 profiles. All 1,242 state sizes matched per build. Both T757 RWKV mismatches remain open. [T763](calibration/verification.md#t763-results).

## P513 — Verify dense, grouped and latent attention settings

**Progress** — **1/1 engine tasks complete** (T764). **P1**

- [x] **T764** *(DONE)* T761, T763. Expose individual checks for attention and MLP biases, Q/K normalization, GQA head grouping and applicable Granite attention, embedding, residual and logits scales. For rows 09 and 12–15 check Q/KV ranks and rotary, non-rotary and value widths against projections, cache and graph consumers. Check row 15's index heads, width and selection budget. Reject compensating width swaps that preserve total dimensions. — Both builds verified 308 checks covering 99 distinct raw fields by release, 63 group ratios and 142 implementation checks. All 17 edits detected. Row 15's full selection budget remains unexercised. [T764](calibration/verification.md#t764-results).

## P514 — Verify expert routing and scaling per layer

**Progress** — **1/1 engine tasks complete** (T765). **P1**

- [x] **T765** *(DONE)* T764. On the 18 routed releases compare sparse layer placement, expert groups, group budget, scoring, selection method, normalization, routed scale, correction bias and shared expert aggregation to the official modules and both paths. Mutate a group or scale without changing expert counts. Use dense neighbors as controls. Keep actual expert IDs and value-dependent activity unknown on meta inputs. — Both builds matched 18 schedules and 834 original routers across the two paths. Of 7,672 checks, 52 cover stored values only. All 30 edits were detected. Expert IDs remain unknown. [T765](calibration/verification.md#t765-results).

## P515 — Verify recurrent and hybrid configuration fields

**Progress** — **1/1 engine tasks complete** (T766). **P1**

- [x] **T766** *(DONE)* T763–T765. Resolve each family's state dimension, expansion, convolution kernel and bias, time-step rank, grouping, chunk size and precision settings where applicable. Match full-depth state shapes, update edges and fixed cache bytes. Check row 58's linear attention head counts, widths and layer schedule. Reject exchanged state axes or changed schedules with unchanged totals. Distinguish initialization settings from inference work. — Both builds matched 143 comparisons over 584 layers and 1,144 fixed planes on 16 releases. Rejected 26 edits, including ten equal-count schedule changes. Five overridden and three stored settings are separate from inference. [T766](calibration/verification.md#t766-results).

## P516 — Check positional behavior at effective limits

**Progress** — **1/1 engine tasks complete** (T767). **P1**

- [x] **T767** *(DONE)* T761–T766. Check per-layer RoPE bases, partial widths, scaling factors, original limits and unrotated layers. Probe positions around each supported transition and cached continuation with small independent rotation references. Distinguish configured context, generation defaults, tested positions and window size. For rows 61–64 and 66 retain unknown limits without a bound declaration or proven inactivity. Reject tokenizer sentinels and lengths inferred from successful requests. — Both builds checked 60 rotary grids at 272 positions and verified 64/69 context values. Row 33 rebuilds at length 4,097. The five missing limits remain unknown. All 14 boundary edits detected. [T767](calibration/verification.md#t767-results).

## P517 — Reconcile quantization and physical storage

**Progress** — **1/1 engine tasks complete** (T768). **P1**

- [x] **T768** *(DONE)* T760, T767. On rows 09, 14 and 15 check FP8 format, block dimensions, scale owners and shapes, mixed widths and tensor spans against pinned headers. Reconcile logical counts and physical bytes separately. Reject a moved scale or compensating byte edits. Recheck row 16's BF16 declaration against FP32 storage and the inventory gaps on rows 39, 59 and 60. Keep conflicts and missing evidence visible until independently resolved at the same revision. — Both builds checked 137,548 FP8 weight and scale pairs and rejected compensating byte edits on four mixed-width releases. All 345 checkpoint verdicts are unchanged, including 19 open. [T768](calibration/verification.md#t768-results).

## P518 — Verify generation defaults and special tokens

**Progress** — **1/1 engine tasks complete** (T769). **P1**

- [x] **T769** *(DONE)* T761, T768. Compare BOS, EOS, PAD, vocabulary bounds and applicable generation defaults against available config, tokenizer and generation files bound to the same release. Check effective overrides, multiple stop IDs, intentionally shared IDs, nulls and absent files. Verify input embedding and output vocabulary bounds independently. Reject a changed stop ID or foreign file and record unavailable sources without guessing defaults. — Both builds verified 369 of 621 checks including both vocabulary axes for all 69 models. Missing release and token evidence leaves 252 unknown. All 21 file substitutions were detected. [T769](calibration/verification.md#t769-results).

## P519 — Report verified computation subtotals separately

**Progress** — **1/1 engine tasks complete** (T770). **P2**

- [x] **T770** *(DONE)* T759, T769. For all 138 paths expose the evidence and coverage of traced products, expanded products, explicit arithmetic, functions, comparisons, setup work and conditional bounds. Keep the 36 opaque profiles visible by site. Reject double counting across scopes and missing components. Preserve the original 450 open compute cells unless the entire corresponding claim gains independent evidence. — Both builds reproduced all 1,002 compute cells and rejected 3,008 edits each. Scoped subtotals are separate from 414 partial and 36 unknown FLOP claims. [T770](calibration/verification.md#t770-results).

## P520 — Cross-check fused and conditional work

**Progress** — **1/1 engine tasks complete** (T771). **P2**

- [x] **T771** *(DONE)* T770. Compare independent formulas and small CPU references for fused attention, normalization, activation, Softplus thresholds and row 15's mask, selection, search and indexed operations. Separate mathematical reference work, observed backend operations and logical data movement. Require backend and input evidence for actual kernel counts. Exercise both branches, equality, masked inputs and missing operands. Keep unresolved costs unknown. — Removed input evidence withheld all 1,416 site counts per build. Clean profiles matched T770. Separate CPU controls establish reference formulas and logical volumes only. [T771](calibration/verification.md#t771-results).

## P521 — Check invariants across request profiles

**Progress** — **1/1 engine tasks complete** (T772). **P2**

- [x] **T772** *(DONE)* T762–T771. Compare the same pinned model across batch, length, cache, mode and supported precision changes. Verify unique parameter ownership and aliases remain stable. Recompute active parameters, retained bytes and product counts independently for each path, including saturation, recurrent state and shared modules. Detect wrong batch factors, repeated layer expansion and substitutions between equal-shaped profiles. — Both builds verified 142/143 new profiles. RWKV also emits an extra position on batch-two BF16 decode. Each build retained all 37 alias groups. [T772](calibration/verification.md#t772-results).

## P522 — Rebuild both matrices and reconcile coverage

**Progress** — **1/1 engine tasks complete** (T773). **P2**

- [x] **T773** *(DONE)* T758–T772. Repeat the [T757 audit](calibration/verification.md#t757-results) twice per build using locked dependencies and the local Transformers checkout at `/Users/hal/build/google-ai/transformers`. Record actual imports and revisions. Reconcile all 5,995 original keys, including the 476 open, with changes explained per release and field. List additions and regressions separately. Report configuration completeness, architecture accuracy, parameter accuracy, path coverage and compute coverage with explicit numerators, denominators and exclusions. Retain the six blockers, gated exclusion, references and numerical controls separately. Repeat Python, Rust, standalone reader, mutation and drift checks and document reproduction commands. — Both builds repeated byte for byte. All original cells matched T757, with no verdict changes. Each build passed 3,710 Python and 93 Rust integration tests. Standalone Rust passed 51 tests. [T773](calibration/verification.md#t773-results).

## P523–P527 design and acceptance

### Baseline and scope

Use the [T773 sample](calibration/verification.md#t773-results) at
`d61c167` and the [69 original identities](#per-model-worklist).
Keep the 5,995 original cells, 476 open cells and 2,526 raw config
pointers frozen. Of 2,234 non-excluded declarations, 1,939 have a
verified link, four only inactive evidence and 291 still need review.
A match for a combined result cannot by itself validate its inputs.

On both builds the cache comparison accepts an integer Qwen3-MoE
switch and malformed SmolLM3 flags rejected by the loader. The
cache audit also accepts a changed Qwen2 cutoff with stale layers
and rejects a disabled SmolLM3 window retained in the config. Fix
the verdicts first. Then trace controls to individual layers. Preserve
the distinction between active dependencies, disabled or overridden
values and settings only stored by the official class.

Use [the cell procedure](#how-to-work-one-cell) offline on Transformers
5.26.0 and the checkout at `/Users/hal/build/google-ai/transformers`.
Use real pins, official full-depth meta modules and existing captures.
Keep synthetic counterexamples separate. Require typed declarations,
missing-evidence and mutation tests, restoration and neighboring controls.
Link each result to release, revision, config digest, report, build and
exact source pointer. No new public schema, weight downloads or remote
execution. The six native blockers, five missing contexts, RWKV batch
errors and incomplete FLOPs remain independently visible. Reopen their
verdicts only with new evidence on the affected profiles.

## P523 — Align raw schedule validation with model loading

**Progress** — **1/1 engine tasks complete** (T774). **P0**

- [x] **T774** *(DONE)* T773. Reject non-boolean Qwen3-MoE switches and malformed SmolLM3 rotation schedules in independent comparisons before cache credit. Reuse loader rules. Test missing, explicit and derived lists, nested scope, conflicting disabled selectors and valid neighboring families. — Each build passed 830 tests and rejected 56 single edits through both loading and comparison. [T774](calibration/verification.md#t774-results).

## P524 — Verify sliding selectors against cache owners

**Progress** — **1/1 engine tasks complete** (T775). **P0**

- [x] **T775** *(DONE)* T774. Resolve 21 switches and 19 cutoffs by family and original layer. Compare declarations, effective settings, schedule and actual K/V layers. Exercise late, zero and beyond-depth cutoffs, explicit overrides and retained disabled windows. Never credit an inactive threshold or a foreign extra as a measured window. — Both builds checked 40 declarations, with nine inference links, 24 inactive and seven stored only. All 40 edits were detected. [T775](calibration/verification.md#t775-results).

## P525 — Bind rotation settings to both paths

**Progress** — **1/1 engine tasks complete** (T776). **P1**

- [x] **T776** *(DONE)* T774. Check each of row 19's 36 rotation flags against its original module and folded prefill and decode owners. Separate the fallback interval. Bind declared partial widths and original context settings only where supported by the official grids, transitions and paired paths. Require exact layer diagnostics for late changes and missing selectors. — Both builds bound 43 inference inputs, one overridden interval and one stored width. All 45 edits failed at the affected input. [T776](calibration/verification.md#t776-results).

## P526 — Check expert placement inputs by family

**Progress** — **1/1 engine tasks complete** (T777). **P1**

- [x] **T777** *(DONE)* T774. Verify six dense prefixes, six sparse steps, five dense exception lists and one LFM2-MoE prefix against effective inputs, actual expert positions and both graphs. Test a changed input yielding the same schedule. Distinguish explicit DeepSeek V3.2 lists, unrelated controls and six legacy frequency declarations from consumed inputs. — Both builds matched 666 paired routed layers and 18 active inputs. Six frequency values were stored only. All 24 edits were detected. [T777](calibration/verification.md#t777-results).

## P527 — Reconcile the original configuration review list

**Progress** — **1/1 engine tasks complete** (T778). **P2**

- [x] **T778** *(DONE)* T775–T777. Replay both builds and reconcile by original identity and typed pointer. Show newly linked, inactive, stored, overridden and still unresolved declarations separately. Reject missing, duplicate, cross-build and stale evidence. Keep the original 291 review pointers and 476 open matrix cells independently auditable. Record commands, totals and remaining priorities. — Both builds matched T773 byte for byte and rejected 545 evidence edits each. 2,009/2,234 declarations now have a verified link. The original 476 open cells remain separate. [T778](calibration/verification.md#t778-results).

## P528–P532 design and acceptance

### Baseline and scope

Start from [T778](calibration/verification.md#t778-results) at
`4c1e0be`. Of 291 review inputs, 182 remain open across 46 releases.
The comparison of gate policies does not check the task return.
An offline control on dense Granite row 24 raised `IndexError` when
asked to expose nonexistent gates. Storage checks already bind FP8
weights to scales but cannot prove runtime activation handling.
Recurrent checks record the initialization settings without testing
the initializer. A matching legacy width does not establish its use.

Extend the existing audits and exact-pointer reconciliation. Reuse
the pinned headers, paired graphs and local Transformers models on
5.26.0 and source 810061e9. Keep constructor, inference, storage and
synthetic initialization findings distinct. Preserve the [original
worklist](#per-model-worklist), 2,526 leaves, 5,995 cells and 476
open cells. Use offline tests, first failing then passing, with lost
evidence, typed changes, adjacent controls and restoration. Do not
change public contracts, fetch weights or execute repository code.
Reconsider legacy parallelism only with a demonstrated dependency.

## P528 — Observe router outputs on the official causal task

**Progress** — **1/1 engine tasks complete** (T779). **P0**

- [x] **T779** *(DONE)* T778. Check 12 output_router_logits declarations against full-depth prefill and cached decode returns. Match enabled controls by ordered gate tensor identity and shape. Isolate the dense no-router case and reject malformed switches or dropped outputs. — Both builds matched 492 gate tensors per path across 11 releases. One dense setting was inactive. [T779](calibration/verification.md#t779-results).

## P529 — Bind DeepSeek storage declarations to physical headers

**Progress** — **1/1 engine tasks complete** (T780). **P0**

- [x] **T780** *(DONE)* T778. Review 16 nested FP8 leaves and three appended depths against pinned R1, V3 and V3.2 indexes and shard headers. Check block axes independently and separate storage observations from dynamic activation, scale encoding and runtime MTP. Preserve the three byte conflicts. — 137,548 pairs per build gave 15 storage links. Four runtime or encoding declarations stay open. [T780](calibration/verification.md#t780-results).

## P530 — Resolve recurrent width and chunk controls

**Progress** — **1/1 engine tasks complete** (T781). **P1**

- [x] **T781** *(DONE)* T778. Check explicit and computed expansion, legacy Mamba dimensions and projection ranks, and grouped scan chunk controls against original modules and both paths. Test equal-valued extras and contradictions with live dimensions. Preserve prefill-only scope. — Both builds checked 24 selectors. Four prefill links, five overrides and 15 stored settings include three width disagreements. [T781](calibration/verification.md#t781-results).

## P531 — Exercise the official time-step initializers

**Progress** — **1/1 engine tasks complete** (T782). **P1**

- [x] **T782** *(DONE)* T781. Replay 21 bounds or floors on isolated synthetic mixers using pinned settings. Compare recovered steps to the independent distribution and exercise the clamp with a changed floor. Preserve RNG and model state. Never use this as learned-weight or inference evidence. — 21 settings reproduced over 30,080 synthetic values per run on each build. Only the floor control clamped them. [T782](calibration/verification.md#t782-results).

## P532 — Reconcile evidence scopes and remaining gaps

**Progress** — **1/1 engine tasks complete** (T783). **P2**

- [x] **T783** *(DONE)* T779–T782. Rebuild the 291-pointer review on both builds. Fail on unsupported promotion, dropped or stale evidence. Report inference, storage, initialization and remaining unknowns separately. Compare with T778 and replay the original matrix. Document commands, limitations and next priorities. — Both builds rejected 1,254 edits each and matched T773 byte for byte. The remaining 110 inputs span 36 releases. [T783](calibration/verification.md#t783-results).

## P533–P536 design and acceptance

Start from [T783](calibration/verification.md#t783-results) at `9dde06a`.
In both builds row 27 keeps the 10,752-wide MLP when only intermediate_size
changes to 2,048. Changing block_ff_dim instead produces 2,048. Toggling
tie_embedding breaks actual weight sharing, but verify_sources reads only
tie_word_embeddings. Row 08 retains activation_function=gelu alongside
hidden_act=gelu_pytorch_tanh. The live task defaults to SDPA, whose
internal accumulation precision cannot be inferred from eager code.

Fix the alias at the existing scalar and declaration checks. Reuse pinned
meta models, both graph paths and exact raw pointers for a decoder audit.
Change one input per control. Require an observable change for inference
credit, distinguish disabled, overridden and retained declarations and
fail on missing or contradictory observations. Keep T773 inputs frozen.
Compare fresh matrices including any new source pointer separately from
verdict changes. No protocol changes, weights or remote code. Revisit
pretraining_tp and FP8 activation settings when a consumer can be exercised.

## P533 — Verify the LFM2 weight sharing alias

**Progress** — **1/1 engine tasks complete** (T784). **P0**

- [x] **T784** *(DONE)* T783. Test true, false, wrong types, contradictory aliases and missing observations in the loader and verifier. Bind the original pointer only on official consuming families and keep adjacent decoders unchanged. — Both builds passed 40 tests including wrong types, missing evidence and nested scopes. [T784](calibration/verification.md#t784-results).

## P534 — Verify LFM2 controls against live consumers

**Progress** — **1/1 engine tasks complete** (T785). **P0**

- [x] **T785** *(DONE)* T784. Check 29 pointers across rows 26–28. Independently vary equal aliases, adjustment, inactive scale and alignment, sharing, and retained convolution, normalization, gating, head and rotation settings. Check all layer widths and paired graph evidence. — Both builds agreed on four inference links, two inactive inputs, one override and 22 retained values. [T785](calibration/verification.md#t785-results).

## P535 — Separate StarCoder2 declarations from observed execution

**Progress** — **1/1 engine tasks complete** (T786). **P1**

- [x] **T786** *(DONE)* T785. Check the 11 inputs on rows 06–08 against all MLPs, normalizations and attention scales. Probe softmax and scaling on both requests with typed controls. Keep backend-specific precision claims bounded by the actual observation. — 11 retained settings, 102 layers and both 7B backends agreed across builds. SDPA internal precision remains unknown. [T786](calibration/verification.md#t786-results).

## P536 — Reconcile the decoder review with the original matrix

**Progress** — **1/1 engine tasks complete** (T787). **P1**

- [x] **T787** *(DONE)* T785–T786. Enforce family, source, scope and control evidence on the original 291 pointers. Test stale and missing observations and the unrelated Granite width. Replay both builds, compare with T773 and T783, document totals, commands and remaining priorities. — Both builds rejected 1,779 edits each. The original and refreshed matrices yielded identical review items. 70 pointers remain open. [T787](calibration/verification.md#t787-results).

## P537–P540 design and acceptance

Start at `0b94dff` with [70 open declarations](calibration/verification.md#t787-results).
The current scalar check accepts `"roep"` on Granite Hybrid. Only the literal
`"rope"` constructs its rotary module. Both upstream builds keep the
Micro shared projection at 8,192 when intermediate_size changes to 1,024.
The same edit moves Tiny's routed width from 512 to 1,024. On Mamba 1.4B
a padding multiple of 16 leaves 50,280 vocabulary rows and a nested
d_state of 32 leaves 16 state columns.

Validate the Granite switch at the shared input boundary. Reuse the
decoder audit, full-depth meta constructors and both pinned paths for
the 22 remaining inputs on these six releases. Require independent
one-field changes and observable enabled controls for inactive inputs.
Fail closed on unsupported values, missing evidence or foreign families.
Keep retained extras separate from verified inference. Preserve the
T773 denominator and compare both builds with T787 offline. No new
protocol fields, remote code or model weights. Revisit the Granite
allowlist when an official implementation consumes another mode.

## P537 — Reject ambiguous Granite Hybrid position settings

**Progress** — **1/1 engine tasks complete** (T788). **P0**

- [x] **T788** *(DONE)* T787. Reject misspellings and wrong types in loading and comparison including nested text. Preserve omitted, null, rope and the pinned nope mode and leave other families alone. — Both builds passed 79 tests including nested inputs and constructed configs. [T788](calibration/verification.md#t788-results).

## P538 — Test Mamba declarations against live consumers

**Progress** — **1/1 engine tasks complete** (T789). **P0**

- [x] **T789** *(DONE)* T788. Check 15 pointers across rows 61–64. Change fused_add_norm, rms_norm, pad_vocab_size_multiple and empty ssm_cfg individually. Inspect every original norm, residual path, embedding, projection and state width. Keep absent fields absent. — 15 retained declarations and 30 fresh control graphs per build. 55 pointers remain. [T789](calibration/verification.md#t789-results).

## P539 — Verify Granite Hybrid position and expert controls

**Progress** — **1/1 engine tasks complete** (T790). **P0**

- [x] **T790** *(DONE)* T788–T789. Check seven pointers on rows 24–25 against the paired paths. Compare disabled and enabled RoPE grids, normalization and shared versus routed widths, including a positive routed control and synthetic corruption. — Two inference switches, three inactive and two retained declarations across 80 layers. [T790](calibration/verification.md#t790-results).

## P540 — Reconcile the hybrid and recurrent observations

**Progress** — **1/1 engine tasks complete** (T791). **P1**

- [x] **T791** *(DONE)* T789–T790. Bind typed controls and observed values to the original families and raw declarations. Reject missing, stale and promoted evidence. Replay the 291 pointers and both matrices on locked and source builds, then publish counts and remaining priorities. — Each build rejected 4,564 edits. 48 pointers remain across 24 releases. [T791](calibration/verification.md#t791-results).

## P541–P545 design and acceptance

[T791](calibration/verification.md#t791-results) leaves 48 inputs on 24 releases.
Start with 12 on rows 20, 40 and 69. In both current builds a negative
num_logits_to_keep passes loading and comparison. A value of -1 slices
eight positions to seven and a single position to zero. The pinned raw
prefill graphs have eight logits positions, while generation preparation
requests only one. Equal config values also obscure which Zamba schedule
and Nemotron H grouping and norm settings drive the model.

Use the existing scalar checks and offline decoder audit. Separate
generation-only observations from the ordinary forward graphs. Vary
one field at a time on official full-depth meta models. Test original
owners, changed paths and missing evidence, with explicit controls
where a setting is masked. Keep the 291-pointer checklist, both request
profiles and all native matrix denominators. Do not infer device kernel
selection, scores or distributed behavior. No protocol change, downloaded
weights or remote code. Revisit the generation checks if the head shape
or cache tests fail after an upstream change.

## P541 — Validate hybrid generation counts

**Progress** — **1/1 engine tasks complete** (T792). **P0**

- [x] **T792** *(DONE)* T791. Reject negative and mistyped counts on the three hybrid families in raw, nested, comparison and object paths. Preserve zero, omission and Bamba's nullable configuration contract. — 126 tests passed per build. Bamba null adds an axis on the measured path. [T792](calibration/verification.md#t792-results).

## P542 — Measure generation head slicing

**Progress** — **1/1 engine tasks complete** (T793). **P0**

- [x] **T793** *(DONE)* T792. Bind each num_logits_to_keep to generation preparation, live head input and output, returned logits and actual K/V growth. Compare 1 versus 2 with a competing caller value on prefill 8 and decode 1 after 13. Keep forward shapes separate. — Three generation-only links. Both builds rejected 1,476 edits. [T793](calibration/verification.md#t793-results).

## P543 — Resolve Zamba attention placement

**Progress** — **1/1 engine tasks complete** (T794). **P0**

- [x] **T794** *(DONE)* T793. Test period and offset with the explicit block list and after removing it. Check original attention owners against an independent schedule and reject missing, stale or reordered evidence. — Both selectors are overridden. 43 inputs remain. [T794](calibration/verification.md#t794-results).

## P544 — Check hybrid mixer controls

**Progress** — **1/1 engine tasks complete** (T795). **P1**

- [x] **T795** *(DONE)* T794. Change the two convolution activations and three kernel flags independently on both paths. Distinguish Nemotron H query groups and RMS epsilon from the actual projections and normalization. Keep unobserved accelerator behavior unknown. — Two inference links and five retained inputs. 36 remain unresolved. [T795](calibration/verification.md#t795-results).

## P545 — Replay and reconcile hybrid evidence

**Progress** — **1/1 engine tasks complete** (T796). **P1**

- [x] **T796** *(DONE)* T793–T795. Challenge controls and graph identities, replay the original and regenerated matrices on both builds, publish counts by scope and prioritize remaining fields. Next candidates are Falcon-40B attention and residual switches, then DeepSeek V2 Lite greedy versus grouped routing. — All 291 items agree. Both builds rejected 4,742 edits. 36 inputs remain across 21 releases. [T796](calibration/verification.md#t796-results).

## P546–P549 Design and acceptance

At T796, 36 declarations in 21 releases lack a classification. On both
builds the loader accepts all 16 combinations of two Falcon layout flags
and null, one, two or three norms. Six fail in the official one-layer
forward. In particular, disabling parallel attention on Falcon-40B
leaves no ln_attn. In the old parallel layout two norms instead leave
no input_layernorm. Reject these combinations before model construction.

For row 65 use B1 prefill 8 and decode 1 after 13. Expect packed
width (Q + 2 × KV) × head width, cached heads 8 versus 1 and an actual
bias operand when enabling ALiBi. A failed forward earns no credit.
For row 13 greedy routing ignores group selection on the observed paths.
Two groups with one retained change a synthetic selection under grouped
routing. Requiring both positive and negative controls protects against
treating a stored setting as an active router decision.

Use the existing decoder and router reports, without extending the
public protocol. Keep numeric behavior of released weights, distributed
execution and the 476 open native cells separate. Run focused red/green
tests, offline regressions and replay with both Transformers builds.

## P546 — Validate Falcon decoder layouts

**Progress** — **1/1 engine tasks complete** (T797). **P0**

- [x] **T797** *(DONE)* T796. Check the constructor and forward truth table on both builds. Reject incompatible norm layouts, wrong scalar types and missing branches before tracing, including nested, comparison and object inputs. Retain working legacy layouts. — Six failing layouts rejected. 340 tests passed per build. [T797](calibration/verification.md#t797-results).

## P547 — Verify Falcon-40B attention and residual controls

**Progress** — **1/1 engine tasks complete** (T798). **P0**

- [x] **T798** *(DONE)* T797. Check the original stack and both graphs. Trace independent changes to ALiBi, architecture and the residual flag. Compare parallel and serial residuals on the valid legacy layout. Separate the required new-layout constructor decision from the legacy forward control. — Three inference links and one stored field. Both builds passed 605 tests. [T798](calibration/verification.md#t798-results).

## P548 — Distinguish greedy and grouped DeepSeek V2 routing

**Progress** — **1/1 engine tasks complete** (T799). **P1**

- [x] **T799** *(DONE)* T798. Bind both greedy controls to all original gates, graph representatives and a synthetic tie-free CPU probe. Vary each group setting separately under both methods. Require a positive grouped effect and reject stale, missing or mistyped evidence. — Two inactive greedy inputs. Both builds passed 56 tests and 156 synthetic gate calls. [T799](calibration/verification.md#t799-results).

## P549 — Reconcile the six reviewed declarations

**Progress** — **1/1 engine tasks complete** (T800). **P1**

- [x] **T800** *(DONE)* T798–T799. Replay the frozen and regenerated matrices on both builds. Challenge identities, requests, selectors and control details. Recount distinct pointers, compare unrelated releases and record remaining priorities. — 291 observations agree. Both builds rejected 5,057 edits. 30 inputs remain across 20 releases. [T800](calibration/verification.md#t800-results).

## P550 — Reject reversed OLMo QKV limits

**Progress** — **1/1 engine tasks complete** (T801). **P0**

[The T800 probe](calibration/verification.md#priorities-after-t800)
showed that both official config classes accept negative and non-finite
float limits. A negative value inverts min and max in all three clamps.
Both builds also reject integer literals. Validate the float domain at
the existing scalar and effective config checks. Preserve omitted and
null values and distinguish 0.0 (an actual zero clamp) from null.
The current version still needs a separate live-path verification for
non-null bounds before assigning credit to rows 1 and 5.

- [x] **T801** *(DONE)* T800. Reject negative, non-finite and mistyped clip_qkv on OLMo and OLMoE. Exercise raw, nested, comparison, constructed and folding paths on both builds. Keep unrelated families unchanged and replay both pinned releases. — Both builds passed 924 tests. The T800 review is unchanged. [T801](calibration/verification.md#t801-results).

## P551–P554 design and acceptance

The [T800 controls](calibration/verification.md#priorities-after-t800)
and [T801 limit checks](calibration/verification.md#t801-results)
leave 30 inputs unresolved. In this version valid clipped OLMo graphs
fail the projection check. A null Phi KV declaration becomes an integer.
Nine other edits preserved both graph shapes and operators.

Use the existing attention traversal and the offline decoder audit.
Check OLMoE normalization before clipping. Preserve null in the raw
record and report effective behavior separately. For Phi, compare
omitted, null and explicit half-width KV heads, including live caches.
For unchanged paths require an identifiable consumer and retain the
narrow stored-only scope. Replay both Transformers builds with negative
controls. No changes to the public schema or model completion criteria.
Keep distributed settings and FP8 declarations open until a consumer
can independently distinguish the inputs.

## P551 — Check clipping on the live projection paths

**Progress** — **1/1 engine tasks complete** (T802). **P0**

- [x] **T802** *(DONE)* T801. Bind all three OLMo and OLMoE clamps to the official config. Check limits, order and edges in prefill and decode. Reject stale, missing and bypassed operations. Retain zero, null and unrelated families. — 60 tests and 12 pinned or controlled exports passed per build. [T802](calibration/verification.md#t802-results).

## P552 — Verify nullable decoder inputs

**Progress** — **1/1 engine tasks complete** (T803). **P0**

- [x] **T803** *(DONE)* T802. Audit rows 1, 5 and 30 against the full official stack, both pinned paths, omission and changed controls. Check Phi KV owners and live cache extents. Reject missing null evidence and stale control values. — Three inference links. 81 decoder selectors and 1,584 rejected edits per build. [T803](calibration/verification.md#t803-results).

## P553 — Locate consumers for retained decoder settings

**Progress** — **1/1 engine tasks complete** (T804). **P1**

- [x] **T804** *(DONE)* T803. Test the nine single-field edits on rows 11, 18, 33, 39, 46 and 67. Check the actual rotary, mask, projection, head and MLP consumers. Keep inconclusive cases open and exercise adjacent releases. — Nine stored-only inputs on six releases. 61 tests passed per build. [T804](calibration/verification.md#t804-results).

## P554 — Recount the frozen review inputs

**Progress** — **1/1 engine tasks complete** (T805). **P1**

- [x] **T805** *(DONE)* T803–T804. Replay both the original and regenerated matrices. Challenge null, types, identities, graph profiles and evidence. Compare every pointer and unaffected release, publish counts and prioritize remaining gaps. — 291 pointers agree, 5,268 edits rejected per build. 18 inputs remain across 14 releases. [T805](calibration/verification.md#t805-results).

## P555 — Reject inconsistent in-place clipping

**Progress** — **1/1 engine tasks complete** (T806). **P0**

At T805 on both builds, replacing all three view inputs with the
pre-clamp tensors while retaining the in-place writes let an
unclipped model pass attention_geometry. Direct check_paths also
accepted matching reversed limits with a negative caller argument.
The pinned paths are unaffected. Move the existing clamp count into
the shared path check and enforce the scalar domain there. Keep
per-port validation for order and data flow. An in-place write can
affect the input even when its return value has no consumers.

- [x] **T806** *(DONE)* T805. Reject bypassed in-place writes and invalid standalone bounds in both modes on both families. Preserve valid clipped and unclipped layouts and replay affected pinned observations on both builds. — Both builds rejected the bypasses and passed 149 focused tests. Pinned results agree. [T806](calibration/verification.md#t806-results).

## P556–P560 design and acceptance

The [T805 priorities](calibration/verification.md#priorities-after-t805)
leave four DeepSeek FP8 and 14 parallelism declarations. On T806 the
graph checker accepts 128.0 for an archived integer 128 in the raw
block dimensions. A non-string method containing "fp8" can trigger an
eight-bit estimate. Preserve the raw input and keep invalid summaries
unknown. Check typed identity before accepting the expert inventory.

In both builds, switching the official pre-load replacement to static
adds activation parameters to dense projections and grouped experts.
Compare all decoder owners to the pinned header pairs. Keep the
appended predictor out of that comparison. Separate this structural
observation from a quantized forward. For V3.2 exercise the official
converter on synthetic tiles and keep the observed F32 storage visible.
Do not infer any released values, deployment or training topology.
Use existing offline audits and leave GraphIR and Model Evidence unchanged.

## P556 — Preserve quantization field types

**Progress** — **1/1 engine tasks complete** (T807). **P0**

- [x] **T807** *(DONE)* T806. Reject type drift in raw DeepSeek graph metadata. Stop deriving methods, formats, activation strings, block geometry or bit estimates from malformed inputs. Exercise valid FP8 and adjacent quantizers. — 23 Python tests and one Rust integration passed per build. Typed changes rejected. [T807](calibration/verification.md#t807-results).

## P557 — Match quantized decoder parameters to archived owners

**Progress** — **1/1 engine tasks complete** (T808). **P0**

- [x] **T808** *(DONE)* T807. Compare dynamic and static pre-load models for rows 9, 14 and 15. Check dense and grouped weight and scale ownership, scalar and per-expert activation slots and exclusions. Require both controls and all archived pairs for layout-only credit. — Three layout controls matched 135,218 decoder pairs per build. No runtime credit. [T808](calibration/verification.md#t808-results).

## P558 — Check the V3.2 scale converter

**Progress** — **1/1 engine tasks complete** (T809). **P1**

- [x] **T809** *(DONE)* T808. Check UE8M0 and float scales, E4M3 values and reconstruction against independent tile expectations. Include signs, zeros, a boundary and an incomplete tile. Report only synthetic conversion and retain the actual header dtype. — Both builds matched six synthetic tile controls and retained the F32 header observation. [T809](calibration/verification.md#t809-results).

## P559 — Separate release declarations from sharding decisions

**Progress** — **1/1 engine tasks complete** (T810). **P1**

- [x] **T810** *(DONE)* T809. Compare original and edited model fields against concrete official TP and EP plans on all 14 affected releases. Exercise two-rank expert ownership with a separate distributed configuration and synthetic IDs where supported. Keep historical training and deployment unverified. — 14 plans compared and 696 synthetic expert banks split on two CPU ranks per build. [T810](calibration/verification.md#t810-results).

## P560 — Reconcile the original review after FP8 controls

**Progress** — **1/1 engine tasks complete** (T811). **P1**

- [x] **T811** *(DONE)* T808–T810. Replay original and fresh matrices in both builds. Challenge missing, mistyped and mismatched evidence, compare the 291 declarations and preserve prior scopes. Document commands, denominators and remaining gaps. — Four scoped observations, 14 unresolved declarations and 5,435 rejected edits per build. [T811](calibration/verification.md#t811-results).

## P561 — Bind checkpoint matches to the archived inventory

**Progress** — **1/1 engine tasks complete** (T812). **P0**

On both regenerated matrices, changing a single comparison's header
digest to another 64-digit hex value still passed 228 checkpoint
requirements outside storage_bytes. Replacing the observed value and
verdict in the three DeepSeek index conflicts and the SmolLM dtype
mismatch also passed. The original archive still contradicted all
four edits. Extend the existing reader check to the other four fields.
Check local source and count consistency while keeping a real issue
specific to its field. An independently trusted baseline remains
necessary if an entire report and its archive are replaced together.

- [x] **T812** *(DONE)* T811. Reject stale digests, shard counts, wrong issue lists, totals and promoted contradictions in filtered queries. Preserve genuine single-file and sharded matches. Replay all 294 original matches and four disagreements per build. — All 294 matches retained and 1,768 edits rejected per build. [T812](calibration/verification.md#t812-results).

## P562–P566 design and acceptance

On both T811 matrices, relabeling only the outcome made 276 product
subtotals pass a filtered strict query. Require independent coverage
for the same graph path. Leave partial arithmetic and opaque kernels
open. Retain the graph replay for independent verification.

On both installed Transformers builds the tiny four-layer RecurrentGemma
decode exports three unused [B,64,4] histories and no RG-LRU inputs.
The actual owners are the temporal blocks. They retain [B,64,3] samples
and [B,64] FP32 state each. The FP32 byte totals coincide. On a reused
model a fresh external KV cache alone changed single-token logits by
0.12. With six cached tokens the first linear layer reported length
zero. Two implicit-position decode steps diverged from full prefixes.

Use the existing cache slots, bind block state only for this family
and restore any previous attributes even after failure. Compare explicit
positions with uncached prefixes, and keep upstream implicit timing
and cross-request reuse separate. Reuse existing GraphIR names.
Keep all synthetic measurements separate from public release credit.
Leave parallel deployment and accelerated FP8 tests open until independent
deployment evidence or an actual kernel is available.

## P562 — Require graph coverage for complete FLOPs

**Progress** — **1/1 engine tasks complete** (T813). **P0**

- [x] **T813** *(DONE)* T812. Reject promoted product, scalar and opaque results in filtered views. Exercise missing, duplicate, stale and valid complete coverage and all T811 partial products. — Rejected 552 promotions per build and retained partial results. [T813](calibration/verification.md#t813-results).

## P563 — Bind RecurrentGemma state to its real owners

**Progress** — **1/1 engine tasks complete** (T814). **P0**

- [x] **T814** *(DONE)* T813. Trace the convolution tail and FP32 state as distinct ports. Require actual updates and restore module state after successful and failed calls. Check prefill, mixed precision, batch and window boundaries. — Verified distinct histories and FP32 states with 366 passes and no warnings per build. [T814](calibration/verification.md#t814-results).

## P564 — Compare RecurrentGemma steps with independent prefixes

**Progress** — **1/1 engine tasks complete** (T815). **P0**

- [x] **T815** *(DONE)* T814. Run seeded CPU prefill and two exported steps. Compare all returned states and logits with fresh full-prefix runs. Exercise reused instances, state corruption and implicit versus explicit positions. — 69 comparisons passed with explicit state and nine separate native conflicts per build. [T815](calibration/verification.md#t815-results).

## P565 — Verify RecurrentGemma cache evidence from configuration

**Progress** — **1/1 engine tasks complete** (T816). **P1**

- [x] **T816** *(DONE)* T814–T815. Reconstruct per-layer owners, window caps, widths, precision and storage from configuration. Reject substituted or missing ports even when the old FP32 sum is unchanged. Check the Rust exporter and Python reader together. — Matched four Rust exports and identified 260 changed or missing observations per build. [T816](calibration/verification.md#t816-results).

## P566 — Replay the public matrix and warning checks

**Progress** — **1/1 engine tasks complete** (T817). **P1**

- [x] **T817** *(DONE)* T813–T816. Compare both builds to T811 and the original public summaries, replay scoped work and run Python and Rust regressions. Document measured limits, denominators and reproducible next steps. — Both matrices matched T811 exactly and all 1,002 compute cells replayed per build. [T817](calibration/verification.md#t817-results).

## P567 — Bind RWKV output measurements to the decode request

**Progress** — **1/1 engine tasks complete** (T818). **P0**

On both T811 builds, copying each observed RWKV shape over its
expectation and relabeling the two mismatches made the strict query
pass. The observed time axes of two and three still contradicted
the one-token requests. Validate each verified shape against the typed
profile and the same release's independently checked text vocabulary.
Fail closed when that evidence is missing, ambiguous or contradicted.
A trusted baseline is still needed to detect replacement of the actual
observation by a plausible value.

- [x] **T818** *(DONE)* T817. Preserve the batch-one match, expose both batch conflicts and reject false promotions in filtered queries. Exercise dtype, missing vocabulary, source, axis and request edits in both environments. — Rejected 56 edits per build across four matrices and retained both native mismatches. [T818](calibration/verification.md#t818-results).

## P568–P572 design and acceptance

With both Transformers builds at T818, a four-head RG-LRU accepts
63 channels at ingestion and then fails to reshape 504 elements.
A two-row decode accepts floating positions and silently broadcasts
a single row. On the T815 seed with three left pads in row two,
default and per-row positions differ by 0.0404 on real FP32 logits.
Explicit zero padding agrees with an unpadded row within 4e-7, but
replacing hidden pads by ID 77 changes real logits by 0.238. A BF16
step differs from a fresh prefix by up to 0.015625.

Use the official local config defaults and the active schedule. Keep
the existing prefill signature and measure its implicit positions
separately. Audit the recurrent math directly from block inputs and
weights. Keep same-path export checks strict and quantify drift from
FP64 and fresh prefixes separately. Do not infer masking equivalence,
change the framework or promote synthetic tests to release evidence.
Retain the T818 RWKV conflicts, compute scopes and deployment limits
until a changed implementation or independent observations are available.

## P568 — Validate active RecurrentGemma groups

**Progress** — **1/1 engine tasks complete** (T819). **P0**

- [x] **T819** *(DONE)* T818. Check effective RG-LRU and KV grouping before loading, tracing or comparing. Cover defaults, truncated patterns, inactive widths and invalid divisors against native execution. — 22 tests passed per build including three active schedule controls. [T819](calibration/verification.md#t819-results).

## P569 — Require one decode position per row

**Progress** — **1/1 engine tasks complete** (T820). **P0**

- [x] **T820** *(DONE)* T819. Match RecurrentGemma position inputs to the declared integer tensor. Exercise broadcast, dtype, missing and distinct row values. Check the causal reader against edited axes and preserve dynamic evidence. — 916 tests passed per build and the reset affected only its own row. [T820](calibration/verification.md#t820-results).

## P570 — Recompute the recurrent block token by token

**Progress** — **1/1 engine tasks complete** (T821). **P0**

- [x] **T821** *(DONE)* T820. Independently evaluate depthwise convolution, grouped gates, resets, accumulator and output in FP64. Verify tails and updates over prefill and two steps, including unequal widths and damaged or absent states. — 57 numerical comparisons passed and six faults were detected per build. [T821](calibration/verification.md#t821-results).

## P571 — Separate padding and precision effects from export errors

**Progress** — **1/1 engine tasks complete** (T822). **P1**

- [x] **T822** *(DONE)* T821. Compare FP32, FP16 and BF16 CPU exports with same-path native outputs and all states. Audit each temporal block against the scan. Measure default versus explicit positions, fresh prefixes, unpadded rows and a masked token substitution independently. — 114 same-path comparisons agreed per build. Reported 222 separate drift measurements. [T822](calibration/verification.md#t822-results).

## P572 — Reconcile both builds and publish the measurement limits

**Progress** — **1/1 engine tasks complete** (T823). **P1**

- [x] **T823** *(DONE)* T819–T822. Recheck real Rust exports, earlier matrices, both Python environments and the warning guard. Record reproducible results, scope and next actions without changing public denominators. — 3,958 Python and 93 Rust tests passed per build. Both matrix and compute files matched T817. [T823](calibration/verification.md#t823-results).

## P573–P577 design and acceptance

At T823 both builds return 22 unsupported paths for each of six
RecurrentGemma decodes. A position tensor can be replaced by token
IDs and layer histories can be crossed without changing any port
dimensions. The FP32 export selects its accumulator after an identity
cast, while BF16 selects before rounding. Validate the actual edges
of the recorded decode using the existing GraphIR reader. Compare
folded owners with all original modules separately. Leave prefill,
unrecognized lowerings and absent evidence unverified. No new protocol
or credit for cached public reports.

T822 also found 108 lower precision disagreements with FP64 and a
padding effect even with zero IDs when one projection bias changed.
Measure local rounding separately from accumulated differences. Keep
the T822 tolerance and synthetic CPU scope. Use one controlled change
per comparison. Leave the T818 external evidence requirements intact.

## P573 — Trace both RecurrentGemma decode state updates

**Progress** — **1/1 engine tasks complete** (T824). **P0**

- [x] **T824** *(DONE)* T823. Follow convolution history, grouped gates, reset positions, FP32 update, returned states and logits on module and ATen exports. Test identical-shape substitutions, missing links, renumbering, mixed precision and an empty convolution tail. — Six originals passed per build. Detected 708 rewires and 756 missing edges. [T824](calibration/verification.md#t824-results).

## P574 — Verify each original temporal owner

**Progress** — **1/1 engine tasks complete** (T825). **P0**

- [x] **T825** *(DONE)* T824. Bind the observed path to the full model schedule, recurrent widths, head groups and kernel. Reject missing representatives, wrong original modules and malformed mappings. Keep attention-only and prefill cases separate. — Seven tests and six full-model comparisons passed per build. [T825](calibration/verification.md#t825-results).

## P575 — Locate lower precision drift in the recurrent scan

**Progress** — **1/1 engine tasks complete** (T826). **P1**

- [x] **T826** *(DONE)* T825. Observe the native convolution and scan boundaries. Recompute gates, normalized update, FP32 recurrence and rounded readout with independent controls. Separate errors local to a stage from whole-prefix differences over both decode steps. — 108 scan replays were exact per build. Measured 324 local differences. [T826](calibration/verification.md#t826-results).

## P576 — Isolate the effect of masked history

**Progress** — **1/1 engine tasks complete** (T827). **P1**

- [x] **T827** *(DONE)* T826. Isolate the zero-pad projection bias with fresh unpadded rows and a convolution-tail control. Check unaffected rows and repeated requests. Keep the masked-ID and explicit-position counterexamples. — Bias raised peak error to 0.003987. Clearing only the three masked projections restored agreement within 6.56e−7. [T827](calibration/verification.md#t827-results).

## P577 — Reconcile graph and numerical verification

**Progress** — **1/1 engine tasks complete** (T828). **P1**

- [x] **T828** *(DONE)* T824–T827. Recheck both framework builds, archived matrix and compute reports, Rust interoperability and warning guard. Document commands, scope limits, outstanding evidence and next priorities. — 3,974 Python and 93 Rust tests passed per build. Matrix and compute reports matched T823. [T828](calibration/verification.md#t828-results).

## P578 — Check RecurrentGemma final normalization and capped logits

**Progress** — **1/1 engine tasks complete** (T829). **P0**

At T828 the output verifier expects a direct path from the linear
head to logits. It rejects both modes on both builds even for the
untouched official exports with caps 30.0, 7.5 and 4.0. Match only
the observed divide, tanh and multiply sequence, using the effective
cap in both places. Reuse the existing offset RMSNorm checks for
the final norm and keep all parameter and token identity checks.
This is independent of the remaining attention and residual work.

- [x] **T829** *(DONE)* T828. Verify the full output head in prefill and decode. Challenge tied and untied projections, changed limits, bypasses, missing links, norm offsets and the two cast forms. Recheck neighboring output heads and T824 graphs. — 74 focused tests passed per build, including six previously rejected cases. [T829](calibration/verification.md#t829-results).

## Downstream Consumer Notes (`rustineverything.app/models/*`, Tracked Externally)

> Plain reference notes for website enhancements backed by `llm-dag-tracer` output (no `[ ]` checkboxes so repository TODO counts track `llm-dag-tracer` deliverables only).

- **FP8 / mixed-precision disk breakdown bar**: render `enrichment.safetensors.dtype_breakdown` alongside module param bars (e.g. DeepSeek-V3 actual `688.57 GB / 641.29 GiB`: `FP8 E4M3` `45,808` tensors `680.57 GB`, `BF16` `316` tensors `7.84 GB`, `FP32` `45,867` tensors `166.22 MB` incl. `45,808` `weight_scale_inv`), updating `"约 671 GB"` prose and showing a warning badge when `index_size_mismatch_ratio` flags inflated HF `index.json` (`1.37 TB` = `1.988x`).
- **Prefill / Decode FLOPs & activation ledger**: display `summary.full_flops` + top-op breakdown (e.g. DeepSeek-V3 HF decode `cache_len=128`: `335.89 GFLOPs`, with naive `kv_b_proj` decompression consuming `264.04 G / 78.6%` vs `71.85 G` for the rest of the network including Top-8 MoE experts).
- **Collapsible L3 FX operator & weight-mapping panel**: keep the curated 43-node schematic as the primary view; link an expandable L3 evidence drawer showing `num_ops`, `op_counts`, `export_strategy`, `has_dynamic_dims`, source `file:line`, and representative `weights[]` FQNs with `matched` / `fused_or_packed` / `tied` / `missing` status (plus traceable `llm-dag-tracer` / `transformers` / `torch` versions & CLI command).
- **Lightweight Tokenizer / Generation / Preprocessor card**: surface `enrichment.tokenizer` (`LlamaTokenizerFast`, `model_max_length=131072`, special tokens, `has_chat_template`), `generation`, and VLM/Audio/Diffusers `preprocessor` metadata (`patch_size`, `merge_size`, `min_pixels`/`max_pixels`, `sampling_rate`).

## Deferred / Re-Evaluate On Trigger (Current Scope)

- **Inference-engine theoretical FLOPs (e.g. matrix-absorbed MLA decode)**: `summary.full_flops` intentionally measures the exact traced `transformers` forward path (`2 * MACs`); re-evaluate adding an optional engine-optimized analytical FLOPs mode only if `>= 2` downstream callers need it inside this CLI rather than deriving from `active_param_count_*` + `kv_cache`.
- **Remaining classified `lerobot 0.7.0` policy types** (`groot` requires remote-code `GR00TN17.from_pretrained`, `wall_x` requires `lerobot[wallx]` `peft`/`qwen-vl-utils`, `cosmos3_*`/`molmoact2`/`fastwam` require `peft`, etc.; note `sac`/`reward_classifier`/`sarm`/`rtc` are unregistered in `lerobot 0.7.0`): detected in `repo_probe.py` with actionable diagnostics; defer loader implementation until a concrete target repo is requested and `llm-dag-tracer extract <repo>` exits `1`.
- **Upstream `transformers` default-config bugs & missing optional packages** (`glm4v*`, `nllb-moe`, `switch_transformers`, `dinat`/`natten`, `timm_wrapper`/`timm`; note `kosmos-2*` passes built-in `T62` sweep while live HF `kosmos-2` failed in `T51`): no fake config overrides; re-evaluate on `transformers` upgrade or if a real HF repo failure class hits `>= 3` architectures.

## Explicit Non-Goals (Current Scope)

- **Single-file `.safetensors` without `config.json` / `model_index.json`** (ComfyUI / Civitai checkpoints): inspectable only via raw header stats; no heuristic graph guessing.
- **Standalone custom TTS/audio scripts lacking unified `config.json`** (e.g. CosyVoice, F5-TTS, Fish-Speech, IndexTTS): re-evaluate if upstream merges into `transformers` or `diffusers`.
- **JAX/Flax-only embodied repos** (native OpenPI JAX, Octo): incompatible with PyTorch `torch.export`; re-evaluate when standard PyTorch `lerobot` or `transformers` ports ship.


## P579–P583 design and acceptance

At T829 the six T824 decode graphs per build receive no attention
verdict. Swapping a past key for the same layer's value at concatenation
still passes all available checks. Each official attention block owns
its rotary buffer and uses a biased output projection. The shared
GraphIR has no independent window declaration. Check positional
provenance and current Q/K/V in the graph, then bind window length,
retention, mask and all original owners to the full official model.
Reuse the existing SDPA and rotary checks. Keep recurrent-only and
attention-only cases separate and require no new protocol fields.

For a window of six and absolute history of eight, attention sees
indices three through eight and retains four through eight. Exercise
short and saturated history, batch-specific positions, component
substitutions and missing evidence. Test the residuals independently
of attention and recurrence internals. Use synthetic CPU values to
cross-check the attention calculation. Keep prefill recurrence and
the T818 external evidence requirements open. No public matrix credit
from synthetic graphs.

## P579 — Verify RecurrentGemma rotary and projection paths

**Progress** — **1/1 engine tasks complete** (T830). **P0**

- [x] **T830** *(DONE)* T829. Follow each observed attention layer from its local Q/K/V projections and position source through partial RoPE, ordered history concatenation and repeated heads to the output projection. Check both modes, missing links, swapped operands and folded coverage. — Both builds rejected 494 substitutions and 560 missing links per build. [T830](calibration/verification.md#t830-results).

## P580 — Check sliding attention against the full model

**Progress** — **1/1 engine tasks complete** (T831). **P0**

- [x] **T831** *(DONE)* T830. Verify all original attention owners, rotary buffers and independent grid, head grouping, scale, causal mask offsets and retained KV updates. Check MHA, GQA and MQA, crossed histories, window limits and inactive layers. — 83 tests passed per build. All six T824 history controls failed as required in a separate replay. [T831](calibration/verification.md#t831-results).

## P581 — Follow both RecurrentGemma residuals

**Progress** — **1/1 engine tasks complete** (T832). **P0**

- [x] **T832** *(DONE)* T831. Verify the embedding scale path, temporal and channel offset RMSNorm, temporal handoffs, gated MLP and both residual joins through the final norm. Exercise wrong branches and missing sites in prefill and decode. — Both builds passed 73 targeted tests covering the two joins and gated channel path. [T832](calibration/verification.md#t832-results).

## P582 — Cross-check numerical sliding attention

**Progress** — **1/1 engine tasks complete** (T833). **P1**

- [x] **T833** *(DONE)* T831–T832. Compare an official CPU attention call with independent rotary, mask, grouped attention, output and cache calculations. Include padding, window rollover, differing positions and single-fault controls. State the numerical scope. — 135/135 comparisons per build passed, with six negative controls and 52 selected tests. [T833](calibration/verification.md#t833-results).

## P584 — Restore decode for recurrent-only RecurrentGemma

**Progress** — **1/1 engine tasks complete** (T835). **P0**

Run before the final T834 regression. [T831](calibration/verification.md#t831-results)
found a cache with no attention layer cannot supply mask sizes on
either framework build. Both accept a prepared empty sliding mask
when no attention call exists. A two-layer CPU probe matched fresh
uncached prefixes at lengths six through eight within 4.77e−7.
Limit this choice to decode with exclusively recurrent blocks.
Keep the tensor interface, mask shape guard and all mixed calls.

- [x] **T835** *(DONE)* T831. Check folded and unfolded graph exports and replay two decode steps against independent fresh official prefixes, including the convolution and accumulator ports. Require no attention verdict and reject wrong mask extents. — Both builds exported both layouts and passed all ten CPU output checks. [T835](calibration/verification.md#t835-results).

## P583 — Reconcile attention and residual evidence

**Progress** — **1/1 engine tasks complete** (T834). **P1**

- [x] **T834** *(DONE)* T830–T833. Recheck both framework builds, graph mutations, archived matrices, interoperability and adjacent families. Document commands, scope, remaining risks and next priorities. — Each build passed 4,015 Python and 93 Rust tests. The T828 archived results are unchanged. [T834](calibration/verification.md#t834-results).


## P585–P589 design and acceptance

At T834 both Transformers builds accept the two [prefill edits](calibration/verification.md#priorities-after-t834)
in the available checks. A six-token prefix needs six distinct
RG-LRU writes. The graph represents each write through a selected
view of a zero buffer, without a direct edge to its later read.
Require the matching destination, token and previous FP32 sum before
the temporal output. In a one-token uncached prefix the normalized
drive is read directly. Kernel one also elides the convolution crop.
Reuse the existing decode projection and gate checks. Expose a
separate prefill verdict without awarding any decode state credit.

Keep the T833 mask and tolerance for numerical comparisons. Separate
same-precision replay from errors against independent FP64 inputs.
Check arithmetic only for observed sites with independent formulas.
Neither these fixtures nor an opaque selection kernel can close a
public compute cell without the [T818 evidence](calibration/verification.md#priorities-after-t818).
No new GraphIR fields, loaders or changes to downstream cards.

## P585 — Trace the uncached RecurrentGemma scan

**Progress** — **1/1 engine tasks complete** (T836). **P0**

- [x] **T836** *(DONE)* T834. Check X/Y, depthwise padding and crop, grouped gates, implicit reset, tokenwise decay, FP32 carry and readout in prefill. Test length one, missing writes, swapped sites, folded and unfolded graphs and unchanged decode. — Both builds detected 976 missing edges and 920 changed inputs. The other 12 substitutions were equivalent ranges. [T836](calibration/verification.md#t836-results).

## P586 — Bind prefill to the full model and request

**Progress** — **1/1 engine tasks complete** (T837). **P0**

- [x] **T837** *(DONE)* T836. Check every original convolution and RG-LRU owner, including nonrepresentative layers. Require the prefill result only on matching requests and leave attention-only stacks unscored. Document the two modes. — Both T834 edits now fail full-model verification in both builds. All 14 selected tests passed. [T837](calibration/verification.md#t837-results).

## P587 — Locate reduced precision attention error

**Progress** — **1/1 engine tasks complete** (T838). **P1**

- [x] **T838** *(DONE)* T833. Compare FP16 and BF16 rotation, sliding histories and grouped attention on padded CPU profiles. Check native replay and independent local FP64 references separately with single-fault controls. Preserve the FP32 threshold. — 432 exact same-precision comparisons per build. All 378 FP64 controls exceeded the unchanged FP32 threshold. [T838](calibration/verification.md#t838-results).

## P590 — Require connected bias operands

**Progress** — **1/1 engine tasks complete** (T841). **P0**

Run before T839. On the folded T836 kernel-two graph, removing
the activation edge to Conv1d still credits 480 traced and 960
expanded bias additions on both builds. Reuse the existing fused
operator input guard for biased linear and convolution calls
and addmm. Preserve intact neighbors and existing matrix counters.

- [x] **T841** *(DONE)* T836. Require bound operands for bias work. Reject missing and duplicate activation edges and absent weights, and replay intact controls. — 80 tests passed per build. Removing the T836 convolution edge now removes all 960 expanded additions. [T841](calibration/verification.md#t841-results).


## P588 — Check temporal compute against independent counts

**Progress** — **1/1 engine tasks complete** (T839). **P1**

- [x] **T839** *(DONE)* T836–T837. Cross-check the recorded projection, padded convolution and grouped gate MACs against full-depth configuration formulas. Separate decode arithmetic from prefill MACs and preserve conditional or unknown costs. Exercise wrong counts and missing evidence. — All 12 graph replays per build matched the independent product counts. Eight matrix controls passed. [T839](calibration/verification.md#t839-results).

## P591 — Read native RecurrentGemma state in the matrix

**Progress** — **1/1 engine tasks complete** (T842). **P0**

Run before T840. All ten T834 export pairs per build pass the
compute replay but fail the matrix runtime checks. Six mixed
cases expect a cache on the output and four recurrent-only cases
query mask sizes on a linear-only cache. Observe state on the
original official blocks and on an explicitly supplied KV cache.
Keep native initialization failures separate from supplied history.

- [x] **T842** *(DONE)* T837–T839. Compare native prefill and one-token updates with folded and unfolded state ports, storage and per-token growth. Fail on missing or stale state and avoid scoring attention when no attention layer exists. — Eight controls and two additional MQA pairs passed per build. The 69 archived cases retained all runtime rows. [T842](calibration/verification.md#t842-results).


## P589 — Reconcile prefill and precision evidence

**Progress** — **1/1 engine tasks complete** (T840). **P1**

- [x] **T840** *(DONE)* T836–T839. Recheck both framework builds, T834 edits, Python and Rust interoperability and archived public matrix and compute reports. Record reproducible scope, outstanding evidence and next priorities. — Each build passed 4,053 Python and 93 Rust tests. All archived public runtime rows and T834 compute results remain unchanged. [T840](calibration/verification.md#t840-results).


## P592–P596 design and acceptance

At a665e87 both T840 environments reproduce the native one-token
64/48 channel failure while the supplied-history graph passes. The
exception aborts the matrix. The current padded replay seeds decode
from explicit positions only. Neither pin set contains RecurrentGemma.
The unmodified official default configuration exports in both builds,
but the matrix leaves active KV count, activation, RMS epsilon, rotary
base and scaling and the five expert fields unknown.

Use the existing offline checks and keep the public protocols stable.
Attach a native diagnostic only to the actual failed call and withhold
the five cache verifications when no native step was observed. Keep
independently checked graph claims. For CPU comparisons use fresh
models, independent caches and a full-prefix control at each step.
For missing declarations require full-depth original owners and
evidence on the exported field. Keep maximum context unknown without
a bound. A public pin must supply repository, immutable revision and
matching original bytes before inclusion. Preserve the T818 requirements
for backend work, input-dependent FP8 and deployment topology. Recheck
RWKV on a new upstream version or a changed frozen replay.

## P592 — Separate native cold starts from supplied histories

**Progress** — **1/1 engine tasks complete** (T843). **P0**

- [x] **T843** *(DONE)* T840. Compare widths 48 and 64 with histories one and two. Identify the observed native convolution failure, keep supplied-state checks, and reject unrelated failures and missing evidence. — Both builds passed 21 controls. The one-token width mismatch now preserves the supplied-history result. [T843](calibration/verification.md#t843-results).

## P593 — Compare padded native timing across decode steps

**Progress** — **1/1 engine tasks complete** (T844). **P0**

- [x] **T844** *(DONE)* T843. Compare implicit and explicit per-row positions, all histories and real-token logits through two CPU decode steps. Separate timing drift from cached execution errors and reject missing or changed observations. — Both builds passed all 360 observed-time prefix checks. Implicit decode consumed zero twice. [T844](calibration/verification.md#t844-results).

## P594 — Verify RecurrentGemma dense defaults and ownership

**Progress** — **1/1 engine tasks complete** (T845). **P1**

- [x] **T845** *(DONE)* T844. Audit offline pins. Check the official dense projection shapes, biases, distinct ownership, activation, RMS epsilon and schedule. Require inventory evidence for inactive experts. Keep raw and effective fields separate. — Twelve fields and eight owner faults passed on both builds. No immutable public pin was found. [T845](calibration/verification.md#t845-results).

## P595 — Bind KV and partial rotary defaults to active layers

**Progress** — **1/1 engine tasks complete** (T846). **P1**

- [x] **T846** *(DONE)* T845. Verify active attention dimensions and local frequency grids across original layers. Require both runtime paths for effective rotation. Exercise missing, altered, recurrent-only and explicitly declared controls. — Both builds passed 41 controls. The default configuration has 12 verified fields, five inapplicable and one unknown. [T846](calibration/verification.md#t846-results).

## P597 — Correct RecurrentGemma parameter roles

**Progress** — **1/1 engine tasks complete** (T848). **P0**

Run before T847. The unmodified official default model exports
587,729,920 parameters as other and zero as attention_or_ssm.
The independent full-model inventory also lacks the recurrent
block and MLP classes. Check the actual owners without classifying
an arbitrary temporal block as an attention module.

- [x] **T848** *(DONE)* T845–T846. Bind temporal parameters to their owners and reconcile dense, attention, recurrent, norm, embedding and output subtotals against independent formulas. Preserve unique totals, tied weights and unrelated classes. Recheck old reports. — Both builds passed 18 controls. All three Rust export pairs kept their unique totals and matched the independent inventory. [T848](calibration/verification.md#t848-results).

## P598 — Require supported defaults in locked replay

**Progress** — **1/1 engine tasks complete** (T849). **P0**

Run before T847. In both builds at 9139c82, changing the observed
default activation to relu passed strict verification with and
without the pinned graphs. The independent comparison exists in
the matrix but the locked verifier does not request it. Reuse the
existing effective rows. Avoid claiming inactive attention settings
or replacing the missing declaration.

- [x] **T849** *(DONE)* T845–T848. Check module-backed RecurrentGemma defaults in locked replay. Reject changed and missing values with and without the graph pair. Preserve explicitly declared fields and inactive attention cases. — Both builds rejected all eight activation edits with matching clean controls. [T849](calibration/verification.md#t849-results).

## P596 — Reconcile the native and architecture audit

**Progress** — **1/1 engine tasks complete** (T847). **P1**

- [x] **T847** *(DONE)* T843–T846. Replay both builds, the official default and reduced synthetic controls, Rust exports, frozen public matrices, numerical checks and regressions. Record scope, remaining gaps and priorities. — Each build passed 4,078 Python and 93 Rust tests. Frozen public and compute results matched T840. [T847](calibration/verification.md#t847-results).


## P599–P603 design and acceptance

At 410896e, both T847 builds let a known parent hide unknown port
and cache descendants. Omitting hidden size or head count also hides
a changed zero growth rate on a recurrent layer. A missing vocabulary
still allows a changed logits width in exploratory report-only replay,
even though the independent full model establishes its output width.

Check the narrowest available source first. Preserve the distinction
between original declarations and module-backed defaults. Reuse the
existing port and storage formulas for both comparisons. A missing
input cannot grant strict credit. A contradiction must be visible
without the GraphIR pair. Retain the frozen cohort, CPU precision
limits and cold-start controls. No new wire format or upstream edits.

## P599 — Respect evidence on causal trace descendants

**Progress** — **1/1 engine tasks complete** (T850). **P0**

- [x] **T850** *(DONE)* T847. Check individual port names, types, shapes, axes and storage entries, including original layer indices. Test inherited proof, explicit missing proof, adjacent conflicts and exact restoration. — Both builds passed 57 checks, including ten new evidence controls. [T850](calibration/verification.md#t850-results).

## P600 — Preserve partial cache comparisons

**Progress** — **1/1 engine tasks complete** (T851). **P0**

- [x] **T851** *(DONE)* T850. Drop each of the four T847 dimensions independently. Check known port axes and individual layer rates even with incomplete totals. Keep unknown axes, absent depth and zero growth distinct. Cover mixed and homogeneous schedules. — Both builds passed 73 checks, including six sparse rate controls. [T851](calibration/verification.md#t851-results).

## P601 — Reconcile sparse captures with framework dimensions

**Progress** — **1/1 engine tasks complete** (T852). **P0**

- [x] **T852** *(DONE)* T851. Replay original raw bytes with and without both pinned graphs. Check affected logits, state ports and storage separately against the full local RecurrentGemma model. Require clean controls, single edits and missing evidence. Keep raw strict failures and avoid credit for inactive settings. — Each build accepted 12 clean exploratory replays and detected all 32 edits. Strict raw gaps remain. [T852](calibration/verification.md#t852-results).

## P602 — Identify native decode position ownership

**Progress** — **1/1 engine tasks complete** (T853). **P1**

- [x] **T853** *(DONE)* T852. Hold padded token IDs and masks fixed across R,R,A,R and A,R,R,R. Observe each original cache slot, default length and actual block positions. Compare implicit, absolute and row-local timing with fresh prefixes. Test wrong counters and positions. Recheck the one-token native limit. — Both builds passed 720 observed-position comparisons. Only the recurrent-first control reset implicit decode positions. [T853](calibration/verification.md#t853-results).

## P604 — Check the request metadata used in trace comparisons

**Progress** — **1/1 engine tasks complete** (T855). **P0**

Run before T854. In both builds at b9380d6, overriding the Qwen3
example's batch size, sequence length, dtype or folding evidence
with an unknown entry still passed strict replay. Check the inputs
to each formula separately. Preserve independent counts, explicit
port conflicts and non-strict handling of incomplete evidence.

- [x] **T855** *(DONE)* T850–T853. Require the request metadata consumed by causal port, state and storage comparisons. Exercise missing child evidence, clean restoration and single contradictions in both modes. — Both builds passed nine request cases and preserved separate port conflicts. [T855](calibration/verification.md#t855-results).

## P603 — Reconcile sparse and numerical validation

**Progress** — **1/1 engine tasks complete** (T854). **P1**

- [x] **T854** *(DONE)* T850–T853. Repeat immutable pin discovery, Rust export, frozen public and compute replays, CPU controls and regression gates in both environments. Report reproducibility, remaining gaps and priorities without adding synthetic cases to the public denominator. — Each build passed 4,117 Python and 93 Rust tests. Public matrices and compute reports matched T847 twice. [T854](calibration/verification.md#t854-results).

## P605–P609 design and acceptance

At bf3e186 the [T854 greedy probe](calibration/verification.md#t854-results)
checks final decisions only in an ad hoc run. On both builds, generating
twice on one instance with different one-token prompts at batch two
changed the second request's logits by up to 0.131 against a clean
prefix, despite identical selected tokens. Lengths five, six and eight
passed with a six-token window. Validate actual block positions and all
eight states separately at each step. Keep fresh, reused and direct
forward runs separate. Never seed the reference from a live cache.

The sparse matrix so far uses default widths or late synthetic edits.
At ten query heads, two KV heads, hidden width 160, LRU width 120 and
kernel two, each recurrent block stores 960 FP32 bytes per sequence.
An attention layer adds 64 elements per token. Check each equation
independently, including which totals require a proven layer count.
Reuse the existing verifier and CPU controls. No wire changes or new
backend assumptions. Keep synthetic checks out of public coverage.

## P605 — Replay greedy generation against full prefixes

**Progress** — **1/1 engine tasks complete** (T856). **P0**

- [x] **T856** *(DONE)* T854. Promote all eight masked cases. Check original block positions, counters, every state, raw logits and selected tokens with fresh full-prefix calls. Reject missing observations and isolated edits. — Each build matched 192 states, 24 batched logits and 48 tokens. All eight fault controls fired. [T856](calibration/verification.md#t856-results).

## P606 — Separate request reuse from window eviction

**Progress** — **1/1 engine tasks complete** (T857). **P0**

- [x] **T857** *(DONE)* T856. Compare fresh and reused calls on both schedules with a six-token window. Test short, boundary and longer prompts with and without explicit masks. Locate stale state separately from positions and tokens. Retain the cold-start limit. — Both builds reproduced 12 stale single-token steps and 84 clean steps. Selected tokens alone missed all 12 differences. [T857](calibration/verification.md#t857-results).

## P607 — Verify independent sparse cache dimensions

**Progress** — **1/1 engine tasks complete** (T858). **P0**

- [x] **T858** *(DONE)* T857. Combine independent LRU channels, grouped KV and a short kernel. Drop individual raw dimensions and challenge known axes, per-layer growth and fixed bytes. Prevent unsupported aggregate conclusions. Preserve determinate conflicts. — Both builds passed 89 checks. Missing depth no longer borrows the reported layer count for recurrent totals. [T858](calibration/verification.md#t858-results).

## P608 — Replay grouped sparse captures with the official model

**Progress** — **1/1 engine tasks complete** (T859). **P0**

At 5805708 both official builds accept an explicit head_dim of 12
with ten query heads and 160 hidden channels. The verifier rejects
the [120,160] query projection by imposing the default quotient on
that override. Check the actual module dimensions, projection shapes
and scales. Exercise grouped RG-LRU gates at original layer indices.

- [x] **T859** *(DONE)* T858. Verify grouped captures with and without pinned graphs. Test omitted declarations, corrupted original modules, changed ports, missing evidence and restoration. Keep raw and module-backed outcomes distinct. — Both builds passed 46 checks. All ten grouped replays accepted clean evidence and detected 30 edits. [T859](calibration/verification.md#t859-results).

## P610 — Check odd partial rotary dimensions

**Progress** — **1/1 engine tasks complete** (T861). **P0**

Run before T860. With head_dim 14 and partial factor 0.5 the official
CPU path works but the framework, geometry and graph checks reject
the seven-channel frequency denominator. The grid uses exponents
0/7, 2/7, 4/7 and 6/7 and rotates eight channels. Verify both numbers,
including the untouched suffix. Keep other families unchanged.

- [x] **T861** *(DONE)* T859. Test prefill and decode, odd denominators, invalid spans, graph edits and a wrong frequency grid. Verify independent numerical agreement in both builds. — Both builds passed 270 FP64 reference comparisons and rejected a wrong denominator despite identical grid shape. [T861](calibration/verification.md#t861-results).

## P611 — Verify greedy scores after EOS suppression

**Progress** — **1/1 engine tasks complete** (T862). **P0**

Run before T860. At f049a8d `check_greedy(64, 257, None, window=6)`
rejects the second row on both builds. The raw maximum is EOS 1.
The three-token minimum suppresses it, selecting 40 or 7 according
to layer order. Keep raw logits independent of the score processor.

- [x] **T862** *(DONE)* T856–T857. Reconstruct the three-step EOS restriction, compare every processed score and test forbidden, changed and missing scores. Keep the fresh reference and reuse diagnostics distinct. — Both builds passed 39 greedy controls and preserved the 40 previous profiles. [T862](calibration/verification.md#t862-results).

## P609 — Reconcile generation and configuration verification

**Progress** — **1/1 engine tasks complete** (T860). **P1**

- [x] **T860** *(DONE)* T856–T859. Repeat offline pin discovery, numerical reports, Rust exports and public and compute replays. Run both regression environments and record remaining evidence gaps, including the backend requirements for opaque costs. — Each build passed 4,173 Python and 93 Rust tests. Frozen matrices and compute reports matched T854. All 16 local reports passed checksum verification. [T860](calibration/verification.md#t860-results).


## P612–P616 design and acceptance

At 2b3cd45 both builds reproduce the [T860 probes](calibration/verification.md#t860-results).
At a three-token horizon and EOS 87, the first row emits 87,0,0 while
the second emits 57,57,57. Allowing both IDs ends the entire batch
after one call. Compare each live prefix independently. Finished
rows still advance the cache and contribute logits but must emit pad.
Keep the original 42 greedy reports reproducible.

At width 64 the same-batch one-token request after an eight-token
prompt differs by up to 0.0775 in the first logits. Changing the
batch removes that difference. Width 48 with hidden size 64 instead
fails on reinitialization. Intervene only on disposable CPU copies
and separate cold-start evidence from numerical disagreements.

At width 120 with ten default query heads and hidden size 160, losing
the bias of linear_x, linear_y, linear_out or conv_1d in original
layer 3 still produces a matching effective cache input. Check the
original projections and distinct parameter owners before accepting
that reference. Reuse the existing verifier, keep raw evidence
independent and make no protocol or external model changes.

## P612 — Verify per-row greedy stopping

**Progress** — **1/1 engine tasks complete** (T863). **P0**

- [x] **T863** *(DONE)* T860. Exercise either row finishing, joint termination and shorter minima on both schedules. Check full scores, forced padding, live row logits, positions, state and step count. Reject truncated or extra evidence. — Both builds passed 59 greedy checks. The ten new profiles matched 208 histories and eight isolated live-row replays. [T863](calibration/verification.md#t863-results).

## P613 — Isolate prior convolution history

**Progress** — **1/1 engine tasks complete** (T864). **P0**

- [x] **T864** *(DONE)* T863. Repeat the five T860 interventions on reversed prompts. Compare all 27 state and logit tensors with fresh generation. Check decision and timing agreement independently. Reject missing or damaged controls. — Both builds reproduced all 270 T860 comparisons. All convolution tails cleared together restored exact generation. Nine faults were detected. [T864](calibration/verification.md#t864-results).

## P614 — Check batch transitions after long prompts

**Progress** — **1/1 engine tasks complete** (T865). **P0**

- [x] **T865** *(DONE)* T864. Exercise same and changed batches after an eight-token prefill on both schedules. Verify width 64 reuse and reset. Separate the width 48 one-token initialization failure from warm runs and longer requests. — Each build detected 12 stale steps in 42 prefix checks. Two more requests failed during initialization. All ten clean transitions matched fresh generation exactly. [T865](calibration/verification.md#t865-results).

## P615 — Validate original recurrent projections

**Progress** — **1/1 engine tasks complete** (T866). **P0**

- [x] **T866** *(DONE)* T860. Verify full-depth input, gate and output projections, convolution bias and ownership for grouped sparse and complete captures. Challenge dimensions, missing parameters and shared modules or parameters. Retain raw gaps and restore clean results. — Both builds passed 87 focused checks. All 18 sparse edits and four new edits across four complete captures were detected and reversible. [T866](calibration/verification.md#t866-results).

## P617 — Check attention settings in sparse references

**Progress** — **1/1 engine tasks complete** (T868). **P0**

Run before T867. At faa6b11 the T866 sparse reference still accepts
an absent attention output bias, the wrong KV bias setting, a changed
hidden size, disabled causality or a different window in layer 2.
Check the original attention projections in the existing framework
comparison. Q, K and V follow attention_bias while the output always
has a bias. Preserve the raw gap and the separate graph checks.

- [x] **T868** *(DONE)* T866. Verify both bias modes, dimensions, ownership, window and causality with grouped KV. Reject one change at a time and replay the original evidence after restoration. — Both builds passed 89 focused checks. Each rejected 18 layer edits and restored the original effective evidence. [T868](calibration/verification.md#t868-results).

## P616 — Reconcile offline evidence and regression

**Progress** — **1/1 engine tasks complete** (T867). **P1**

- [x] **T867** *(DONE)* T863–T866. Reproduce CPU reports and frozen public and compute matrices on locked and source builds. Check available pins and measured kernel evidence, Rust compatibility, regression membership and remaining unknowns. Do not credit synthetic controls as release evidence. — Both builds passed 4,226 unique Python and 93 Rust tests. Frozen public and compute reports matched T860. All 12 archived reports passed checksum verification. [T867](calibration/verification.md#t867-results).


## P618–P622 design and acceptance

On 9f741f4 both T867 builds still accept a zeroed FP32 frequency
table or an attention output bias borrowed from another layer's
normalization as a matching effective cache input. They also accept
a floating-point window equal to the integer setting. Reuse the
independent default RoPE formula and the full model's parameter
ownership check. Meta buffers establish layout only. Keep the raw
declaration, framework comparison and graph observations separate.

Follow the [T867 priorities](calibration/verification.md#priorities-after-t867)
on the same two offline builds. Head widths 10 and 14 need six and
eight rotated channels respectively. Check the actual rounded buffers
and untouched suffix before interpreting FP64 drift. For staggered
stops keep the original seed, masks and prefix references. With the
second prompt ending in 116 the attention-first schedule reaches EOS
83 on call two. The recurrent-first suffix 113, 23, 68 reaches EOS 11
on call two. Replay both row orders. No new protocols, downloads or
release credit for synthetic inputs.

## P618 — Verify original and active rotary tables

**Progress** — **1/1 engine tasks complete** (T869). **P0**

- [x] **T869** *(DONE)* T867. Check both independent tables in sparse references and complete prefill and decode captures. Reject missing, aliased, corrupted and same-size wrong-denominator tables. Preserve clean and meta-only controls. — Each build passed 95 focused tests and rejected 28 reversible edits in both captured modes and the sparse reference. [T869](calibration/verification.md#t869-results).

## P619 — Verify attention parameter ownership and settings

**Progress** — **1/1 engine tasks complete** (T870). **P0**

- [x] **T870** *(DONE)* T869. Reject same-shape attention aliases outside the projection set and non-integer window or head settings. Keep legitimate embedding ties. Verify raw gaps and restore the original effective result. — Both builds passed 97 checks and rejected ten edits with each embedding policy. Legal embedding ties remained valid. [T870](calibration/verification.md#t870-results).

## P620 — Replay odd grids in reduced precision

**Progress** — **1/1 engine tasks complete** (T871). **P0**

- [x] **T871** *(DONE)* T869. Extend T838 to the T861 grid in FP16 and BF16. Check frequency rounding, rotated prefix, untouched suffix, SDPA and retained KV. Report local and full-prefix drift separately and reject single faults. — Each build reproduced 864 same-dtype checks exactly. All 756 FP64 comparisons exceeded the unchanged FP32 tolerance. [T871](calibration/verification.md#t871-results).

## P621 — Check staggered EOS on successive calls

**Progress** — **1/1 engine tasks complete** (T872). **P0**

- [x] **T872** *(DONE)* T863. Verify two-call completion in both layer schedules and row orders. Replay scores, tokens, positions, cache and live-row logits. Challenge a changed final decision, incomplete histories, truncation and extra calls. — Both builds passed 69 cases. All 64 histories, eight batched logits and four isolated replays met the FP32 threshold. [T872](calibration/verification.md#t872-results).

## P623 — Recheck compute coverage and MAC evidence

**Progress** — **1/1 engine tasks complete** (T874). **P0**

Run before T873. At 146f1a6, changing both sides of a coverage
comparison from partial to complete or an arbitrary label passes
all 138 filtered public queries, including 36 with opaque costs.
Changing the FLOPs per MAC to one or a floating-point two also
passes. Validate the two GraphIR conventions and their provenance.
Check both product totals and opaque sites for the same component
and request before accepting complete coverage, even on a filtered
read. Preserve partial and unknown classifications, legacy reports
and the distinction between a correct label and complete work.

- [x] **T874** *(DONE)* T872. Challenge filtered coverage, MAC and product queries with matching but contradictory values, changed provenance and missing evidence. Check original and restored reports on both builds. — Each tested matrix retained 276 valid queries and rejected 1,380 edited conventions and 108 opaque-site promotions. [T874](calibration/verification.md#t874-results).

## P624 — Verify activation byte totals

**Progress** — **1/1 engine tasks complete** (T875). **P0**

Run before T873. In the T874 experiment each build still accepted
1,104 edits to 276 verified activation byte counts. GraphIR uses
unsigned 64-bit integers and each original operator appears at
least once. Reuse T874's summary evidence checks for both byte
counters. Enforce the lower bound when both values are verified.
Missing repeats can leave expansion unknown while traced bytes
remain useful. Keep this separate from complete FLOPs coverage.

- [x] **T875** *(DONE)* T874. Check typed byte values and same-trace totals. Reject negative, boolean, overflowing, inverted or unbacked claims. Preserve independent measurements, historical queries and adjacent profiles. — All 101 matrix tests passed per build. Each matrix preserved 276 clean queries and rejected 1,104 byte edits. [T875](calibration/verification.md#t875-results).

## P625 — Bind public compute to the captured trace

**Progress** — **1/1 engine tasks complete** (T876). **P0**

Run before T873. At 3e7e12e swapping the prefill and decode pointers
on coverage or FLOPs per MAC passes all 276 public queries per build.
In four unrolled RWKV and Zamba requests both activation totals match
but adding one to the expanded value passes. Use the separate public
trace.folded observation to anchor the pointer and repeat policy.
The 138 public requests have this observation. The separate reference
cohorts do not. Preserve their existing within-compute checks.

- [x] **T876** *(DONE)* T875. Require a unique verified folding observation for the public component and typed request. Reject substituted, missing and malformed evidence. Require equal paired totals without folding. Recheck all three matrix generations. — Each build passed 105 matrix tests. All 276 trace substitutions and four inflated unrolled totals failed on each matrix. [T876](calibration/verification.md#t876-results).

## P622 — Reconcile offline evidence and release coverage

**Progress** — **1/1 engine tasks complete** (T873). **P1**

- [x] **T873** *(DONE)* T869–T872. Reproduce numerical and public matrices on locked and source builds. Check available pins, measured costs, prior report compatibility, CLI controls and complete regression membership. Retain unresolved cells without independent evidence. — Each build passed 4,269 distinct Python and 93 Rust tests. All 12 archived reports passed checksum verification. Native and field coverage were unchanged. [T873](calibration/verification.md#t873-results).


## P626–P629 design and acceptance

At 38fbb16 the two local caches supplied no missing pinned checkpoint
or Mamba position evidence. A trusted whole-matrix comparison caught
all 276 paired activation byte changes per build. A filtered required
field still accepted a one-parameter increase on both sides of each
of 69 unique totals and 138 active counts. The same experiment passed
on 207 cache counts, 138 output widths and 69 layer maps.

Use two levels of checks. For a public parameter query, recompute the
sum of the nine unique roles and the routed slots per token. For a
consistent substitution across all witnesses, regenerate native cases
from trusted original graphs, local pins, the Rust exporter, full
official meta models and paired archives. Reuse the matrix builder
and drift comparison. This replay must work without a prior matrix,
batch reports or a new public schema. It verifies reproducibility of
each verdict, including unknowns. Keep the six native blockers, gated
release, fixtures and synthetic controls outside its denominator.

## P626 — Reconcile unique parameters with their owners

**Progress** — **1/1 engine tasks complete** (T877). **P0**

- [x] **T877** *(DONE)* T873. Check public unique and role totals with the original text inventory even on a single-field query. Reject bad types, units, pointers, duplicates and missing support. Preserve reference and unrelated observations. — Both builds preserved 690 queries and rejected 3,450 edits per matrix across T773, T867 and T873. [T877](calibration/verification.md#t877-results).

## P627 — Recompute active parameter counts

**Progress** — **1/1 engine tasks complete** (T878). **P0**

- [x] **T878** *(DONE)* T877. Subtract inactive routed slots using the two verified expert declarations and exact division. Account for the embedding once. Check dense, routed, shared and tied cases, all three expert count spellings and missing evidence. — Both builds preserved 138 active counts and rejected 690 value and 360 expert evidence edits per matrix. [T878](calibration/verification.md#t878-results).

## P628 — Rebuild native evidence from the original graphs

**Progress** — **1/1 engine tasks complete** (T879). **P0**

- [x] **T879** *(DONE)* T873. Add unfiltered native replay to the matrix reader. Bind the pinned worklist, graph pair, versions, config bytes and independent archive inputs. Regenerate all native cells and compare by identity. Detect balanced parameter edits, coordinated trace and cache edits, missing rows, changed metadata and unknown promotions. — Both builds reproduced all 5,995 native cells in T873 and localized 832 changes. T773 retained the single T787 source difference. [T879](calibration/verification.md#t879-results).

## P630 — Reject duplicate expert declarations

**Progress** — **1/1 engine tasks complete** (T881). **P0**

Run before T880. A second expert row marked inapplicable bypassed
the filtered active count check on both builds. All 72 routed and
204 dense queries accepted the duplicate. Check uniqueness before
ignoring inapplicable rows. Keep unique parameter queries independent.

- [x] **T881** *(DONE)* T878. Reject duplicate expert counts and top-k rows in either order even when one row is inapplicable. Recheck clean and restored active counts. — Both builds rejected all 552 duplicated inputs per matrix in either order and preserved independent totals. [T881](calibration/verification.md#t881-results).

## P629 — Reconcile replay and coverage

**Progress** — **1/1 engine tasks complete** (T880). **P1**

- [x] **T880** *(DONE)* T877–T879. Verify original, changed and restored public reports on locked and source builds. Check the older matrices and numerical controls, compare fresh exports and reconcile test IDs. Report remaining gaps separately from replay success. — Both builds passed 4,292 unique Python tests and 93 Rust tests. All 14 archived reports passed checksum checks. Native and field coverage remained unchanged. [T880](calibration/verification.md#t880-results).


## P631–P634 design and acceptance

At bd12731 both T880 environments still lack the three sets of
shard headers and five explicit Mamba position limits. A filtered
required query accepted 345 altered public cache fields per build.
Changing both sides of a comparison preserved the verdict for
every field on each of the 69 native passes. Original graph replay
detects these edits but requires the captures and the Rust CLI.

For a public decode query use the existing observations in the
matrix. Bind the requested measurement to its original source,
check the declared depth and layer owners, then expand the paired
past and present ports. The 13 to 14 token transition reproduces
all current per-layer rates. On six profiles using one model dtype
for fixed states gives the wrong byte count. Use each port's own
precision. Keep this check local to the public reader. The observed
step alone cannot establish an amortized rate for a grouped index
or a saturated window. Do not infer those from a zero difference.
Retain native replay for substitutions across all sources.

## P631 — Check per-layer cache counts

**Progress** — **1/1 engine tasks complete** (T882). **P0**

- [x] **T882** *(DONE)* T880. Bind the two element fields to a unique decode measurement, the declared depth and original layer map. Require unsigned counts, correct length and exact sum. Test omitted, duplicate and altered peers on filtered queries. — Both builds preserved 138 queries and rejected 3,588 changes per matrix on T773, T867 and T880. [T882](calibration/verification.md#t882-results).

## P632 — Recompute token growth from paired ports

**Progress** — **1/1 engine tasks complete** (T883). **P0**

- [x] **T883** *(DONE)* T882. Pair decode inputs and outputs, check ownership and expand the rates and growing bytes per sequence. Test balanced edits, invalid shapes, broken pairs, MLA index keys, unfolded layers and the state-free Nemotron MLP owner. — Both builds retained 207 clean queries and rejected 189 balanced transfers and 1,242 port edits per matrix. [T883](calibration/verification.md#t883-results).

## P633 — Verify fixed states and cache layout

**Progress** — **1/1 engine tasks complete** (T884). **P0**

- [x] **T884** *(DONE)* T883. Recompute fixed bytes from the individual state widths and infer the layout from the observed roles. Test mixed BF16 and FP32, numbered RWKV slots, pure and hybrid states and conflicting evidence. Document the public query scope. — Both builds preserved 345 clean fields and rejected 3,456 value, provenance and precision edits per matrix. [T884](calibration/verification.md#t884-results).

## P634 — Reconcile cache evidence and native replay

**Progress** — **1/1 engine tasks complete** (T885). **P1**

- [x] **T885** *(DONE)* T882–T884. Repeat clean, edited and restored queries on old and fresh matrices on both builds. Reconcile native graph replay, numerical and compute controls, Python and Rust regressions and remaining public evidence gaps. — Both builds localized 333 coordinated edits, reproduced 1,242 storage observations and passed 4,306 Python and 93 Rust tests. [T885](calibration/verification.md#t885-results).


## P635 — Verify public request and logits ports

**Progress** — **1/1 engine tasks complete** (T886). **P0**

During T885 a paired edit to the last dimension of the first
non-cache input or output passed all 276 filtered queries on both
builds. The public requests and independent vocabulary already
determine those shapes. Reuse the public trace evidence checks
for a single selected field. Require the exact request order,
integer inputs and vocabulary-sized floating logits. A prefill
has no past ports. Decode keeps its paired state suffix and RWKV
omits mask and position inputs. Falcon Mamba and Nemotron Nano
produce FP32 logits on BF16 traces, so a dtype equality rule would
reject four correct observations. Leave exact cast attribution
to the independent graph replay.

- [x] **T886** *(DONE)* T885. Validate prefill and decode input and output queries against the public profiles, vocabulary and decode states. Cover missing support, substitutions, RWKV, promoted logits, old reports and restored evidence on both builds. — Both builds retained 276 clean queries and rejected 2,137 edits per matrix, including all 276 original shape changes. [T886](calibration/verification.md#t886-results).


## P636 — Check direct layer map queries

**Progress** — **1/1 engine tasks complete** (T887). **P0**

At febb201 replacing the first owner with one failed all 69 public
cache checks per build but passed all 69 direct layer queries.
The original maps use one layer type per representative. Both traces
agree on folding for 67 folded and two unfolded models. Verify these
properties on direct reads using the existing depth and schedule
witnesses. Do not require cache counts to read an independent layer
map. Distinguishing equal-shaped parameter layouts still needs
the original graphs and official model.

- [x] **T887** *(DONE)* T886. Apply layer checks to filtered public representative queries. Verify shared layer type, dense owner order, both folding flags, original depth and identity when unfolded. Recheck prior matrices, edits and restored results. — Each build preserved all 69 maps and rejected 690 edits per matrix. All 4,312 distinct Python tests passed. [T887](calibration/verification.md#t887-results).


## P637–P640 design and acceptance

At f83e42b the two offline builds have no new pinned headers or
position limits for the eight local gaps checked in T885. On rows
01, 12 and 15, adding a repeat at one activation, normalization
or selector site passed all 16 trials per build after recalculating
the graph subtotals. Row 01 prefill gained 196,608 SiLU FLOPs.
The graph and its recount share the same multiplicities.

Reuse the full-depth dispatch observation in T756. Match a multiset
of actual calls against each original owner expanded from the verified
layer schedule. Include shapes, effective dtypes and cost-relevant
arguments. Reject missing and extra calls even when totals balance.
Keep setup outside the measured forward. There is no new protocol,
second forward, change to the MAC convention or promotion of partial
coverage. In particular, 3,031 expanded opaque calls do not disclose
kernel FLOPs. Only revisit those costs with independent per-kernel
measurements. Preserve both build-specific paths and the T885 outputs.

## P637 — Check routed and indexed calls

**Progress** — **1/1 engine tasks complete** (T888). **P0**

- [x] **T888** *(DONE)* T887. Resolve the 44 LFM2 MoE selector dtype differences. Check top-k, searchsorted and indexed writes against actual full-depth calls in both modes. Exercise owner, repeat, argument, operand and missing-call controls while keeping the conditional checks. — Both builds restored 44 FP32 routing inputs and checked both indexer paths, including all 61 decode writes. [T888](calibration/verification.md#t888-results).

## P638 — Count explicit functions on original layers

**Progress** — **1/1 engine tasks complete** (T889). **P0**

- [x] **T889** *(DONE)* T888. Check SiLU, GELU, ReLU, sigmoid, tanh and explicit rotary and exponential calls against full execution. Reject changed modes and late-layer omissions. Require the original owner multiplicity on all expanded scalar subtotals, including work outside the stack. — Each build matched 22,364 additional calls and rejected 1,815 edits across 138 paths. [T889](calibration/verification.md#t889-results).

## P639 — Check normalization and reduction calls

**Progress** — **1/1 engine tasks complete** (T890). **P0**

- [x] **T890** *(DONE)* T889. Reconcile LayerNorm, powers, reciprocal roots, explicit softmax and reductions with dispatch. Test equal-volume substitutions and missing calls. Distinguish explicit softmax from fused attention. Document count scope and exclusions. — Each build matched 50,626 additional calls and rejected 3,192 edits across all monitored operators. [T890](calibration/verification.md#t890-results).

## P640 — Replay the operator evidence

**Progress** — **1/1 engine tasks complete** (T891). **P1**

- [x] **T891** *(DONE)* T888–T890. Replay all 138 public requests in both builds. Reconcile actual and expected call counts, altered and restored evidence, historical matrix and compute exports, Python and Rust regressions and remaining gaps. — Both builds reproduced the historical reports and rejected 6,384 changes each. All 4,324 Python and 93 Rust tests passed. [T891](calibration/verification.md#t891-results).


## P641 — Verify explicit binary calls

**Progress** — **1/1 engine tasks complete** (T892). **P0**

The [T891 control](calibration/verification.md#t891-results) passed
138 same-cost substitutions per build. Reuse the full-call check
on explicit add, subtract, multiply and divide. Observe the functional
SDPA boundary to keep internal operations separate. Give LongRoPE a
cold direct decode with an independently constructed history. Check
both real and complex tensors. The T891 trial matched these calls
on all paths. A failed match must identify the original module.
Keep the traced request, MAC counters and partial verdicts unchanged.

- [x] **T892** *(DONE)* T891. Reject same-cost substitutions and extra original calls, test attention and LongRoPE boundaries and complex products, replay all 138 paths and compare per-op totals and saved reports in both builds. — Each build checked 194,185 calls and rejected 138 same-cost substitutions. All 4,328 Python tests passed. [T892](calibration/verification.md#t892-results).

## P642–P645 design and acceptance

On T892 both builds accepted the same two-layer Qwen2 model
after its last query projection stopped passing bias to functional
linear. The parameter, output shape and product work stayed intact.
[T892](calibration/verification.md#priorities-after-t892) also
identified a gap of 83,561,888 prefill and 12,180,478 decode FLOPs
between the explicit subtotal and the checked call formulas.

Extend the original forward observer. Compare biased linear and
Conv1d calls at their functional boundary before lowering, then
match remaining explicit operations by ATen overload. Require the
original module, effective operands, arguments and multiplicity.
Test omission and substitution with unchanged product totals.
Recalculate selected costs from observed dimensions, including
padded convolution outputs before cropping. Separate RWKV parameter
setup, integer scans, conditional bounds and fused internals.
Keep both public protocols and partial compute verdicts unchanged.
Use only the existing offline public pairs and synthetic controls.

## P642 — Verify functional bias calls

**Progress** — **1/1 engine tasks complete** (T893). **P0**

- [x] **T893** *(DONE)* T892. Reject skipped or extra bias calls and changed convolution geometry. Exercise folded and unfolded owners, keyword arguments, padded RecurrentGemma prefill, decode and shared weights. Reconcile bias counts on the pinned requests. — Both builds matched 4,650 biased calls and all bias subtotals across 138 public paths. [T893](calibration/verification.md#t893-results).

## P643 — Verify remaining explicit scalar arithmetic

**Progress** — **1/1 engine tasks complete** (T894). **P0**

- [x] **T894** *(DONE)* T893. Match in-place addition and division, reverse subtraction, reciprocal and polar calls. Check cold and cached RWKV separately and keep weight rescaling outside request work. Test missing, changed and restored operations. — Both builds reconciled the remaining 4,014,752 prefill and 542,206 decode explicit FLOPs. RWKV setup is separate. [T894](calibration/verification.md#t894-results).

## P644 — Verify function and comparison inputs

**Progress** — **1/1 engine tasks complete** (T895). **P1**

- [x] **T895** *(DONE)* T894. Check scalar-base power, floating clamp and maximum calls against original operands and bounds. Test same-size substitutions, integer exclusions and zero-FLOP function entries. Explain the scope in the replay instructions. — Both builds checked 346 additional calls and preserved the integer indexing distinction. [T895](calibration/verification.md#t895-results).

## P645 — Reconcile explicit work with the public matrix

**Progress** — **1/1 engine tasks complete** (T896). **P1**

- [x] **T896** *(DONE)* T893–T895. Recalculate each public path from observed calls in both builds. Compare per-operator, function and comparison counts, mutation controls and restored reports. Replay the historical matrix, check regression suites and record remaining evidence gaps. — Each build matched all explicit subtotals, rejected 8,892 edits and passed 4,335 Python and 93 Rust tests. [T896](calibration/verification.md#t896-results).

## P646 — Bind bias operands to registered parameters

**Progress** — **1/1 engine tasks complete** (T897). **P0**

[T896](calibration/verification.md#t896-results) accepted swapping
equal-size key and value biases in the model and convolution bias
references in the graph. All 4,650 public biased calls in each
build used a registered bias. Match the relative parameter path
inside the actual module with the path in the representative graph.
Reject a missing or unrelated parameter. Keep the graph and model
checks independent. Preserve valid folded calls, tied parameters,
the root head and Mamba's convolution weight views. Restrict this
check to the direct bias evidence observed here.

- [x] **T897** *(DONE)* T896. Reject same-shape parameter swaps at the functional and graph boundaries. Check both request modes, restore inputs and replay the public calls in both builds without changing the reported work. — Each build rejected 548 new bias edits and all 8,892 prior controls. The 138 compute paths reproduced unchanged. [T897](calibration/verification.md#t897-results).


## P647–P651 design and acceptance

At `f90b16c`, both builds accepted swapped Qwen2 key/value and
gate/up weights, an unrelated output table, a repeated residual
input and exchanged rotary tables. Neither the tensor sizes nor the
per-module FLOPs changed. The [T897 recommendations](calibration/verification.md#priorities-after-t897)
call for independent evidence from the original layers.

Use the existing meta forward and graph paths. Each build observed
31,526 Linear calls, 1,668 router projections (640 with converted
weights) and 1,144 Conv1d views across 69 public pairs. Check the
registered object or its demonstrated transformation at the point
of use. Exercise a late original layer behind a folded representative,
an equal-cost substitution, missing evidence and restoration.
Check live skip and angle producers only on supported paths. Preserve
GraphIR, Model Evidence, public counts and partial coverage. Recheck
the unresolved fields against the pinned offline inputs only.

## P647 — Bind direct projection weights

**Progress** — **1/1 engine tasks complete** (T898). **P0**

- [x] **T898** *(DONE)* T897. Require the original Linear parameter in biased and bias-free calls, including the tied head and cold RWKV rescaling. Reject same-size substitutions in prefill and decode. — Both builds rejected all ten substitutions and passed 17 targeted tests. [T898](calibration/verification.md#t898-results).

## P648 — Verify functional router weights

**Progress** — **1/1 engine tasks complete** (T899). **P0**

- [x] **T899** *(DONE)* T898. Trace direct and converted router operands to their registered owner. Match effective shapes, dtypes and multiplicity even without bias. Reject a replaced cast source and broken graph conversion. — Both builds rejected direct and cast router substitutions and passed 27 focused cases. [T899](calibration/verification.md#t899-results).

## P649 — Check convolution weight views

**Progress** — **1/1 engine tasks complete** (T900). **P0**

- [x] **T900** *(DONE)* T899. Verify direct convolution parameters and depthwise views in both graph and forward. Reject a different layer, missing source and changed layout. Cover biased and bias-free paths. — Both builds rejected six live substitutions plus graph edits and passed 19 focused cases. [T900](calibration/verification.md#t900-results).

## P650 — Verify live residual and rotary producers

**Progress** — **1/1 engine tasks complete** (T901). **P1**

- [x] **T901** *(DONE)* T900. Reproduce the late Qwen2 duplicate skip and reversed angle tables independently of graph edits. Check the original operands at consumption and document the supported scope and exclusions. — Both builds rejected twelve original-layer edits and passed 42 targeted cases. [T901](calibration/verification.md#t901-results).

## P651 — Reconcile both public replays

**Progress** — **1/1 engine tasks complete** (T902). **P1**

- [x] **T902** *(DONE)* T898–T901. Reconcile observed calls with the frozen pairs, rerun mutation and restoration controls, compare matrix and compute artifacts, check the regression suites and record which unresolved fields have new evidence. — Each build matched 230,409 calls, rejected 12,332 edits and passed 4,367 Python and 93 Rust tests. [T902](calibration/verification.md#t902-results).


## P652 — Check live Qwen2 rotary views

**Progress** — **1/1 engine tasks complete** (T903). **P0**

[T902](calibration/verification.md#t902-results) reproduced eight
zero-stride substitutions. At each live product, compare the Q/K
operand with the head split and transpose of its actual projection,
and each angle operand with its original table expanded on axis 1.
Verify shape, dtype, strides and offset along with object origin.
Keep the check local to the observed Qwen2 implementation.

- [x] **T903** *(DONE)* T902. Reject aliased Q, K, cosine and sine inputs. Cover prefill, cached decode and restoration. Replay the eight pinned Qwen2 pairs in both builds, check the matrix suite and preserve the existing reports. — Each build rejected eight synthetic edits and 16 edits on public pairs. All 138 clean requests reproduced T902. [T903](calibration/verification.md#t903-results).


## P653–P657 design and acceptance

At e7b4ca7 each [T903 build](calibration/verification.md#priorities-after-t903)
accepted 24 changes with unchanged product subtotals. On two-layer
Qwen2, Llama and Mistral with four Q and KV heads, negate the first
half instead of the second, exchange rotated Q and K, detach the last
value projection or return the input of the last input norm. Repeat
in prefill and cached decode. The current replay checks tensor sizes
and selected input views but loses the producers at these joins.

Follow only the observed operators in the existing full-depth replay.
Require the same layer, role, original object and layout where applicable.
Exercise a single changed operand behind a folded layer, missing evidence
and clean restoration in both modes. Cover equal heads, grouped heads
and the materialized KV repeats observed on meta. Keep prefix creation
out of decode costs. Enable additional families only after confirming
the live contract. Preserve public protocols, counts and partial coverage.

## P653 — Check both halves and rotary sums

**Progress** — **1/1 engine tasks complete** (T904). **P0**

- [x] **T904** *(DONE)* T903. Bind the negative second half and positive first half to the same original Qwen2 head as the cosine product. Require both products in the corresponding sum. — Both builds rejected all 12 late-layer edits and passed 32 focused cases. [T904](calibration/verification.md#t904-results).

## P654 — Check live attention inputs

**Progress** — **1/1 engine tasks complete** (T905). **P0**

- [x] **T905** *(DONE)* T904. Require the rotated Q and K and the original V at SDPA. Check cache joins against each layer's actual history and trace grouped repeats through materialization. Reject swaps and detached inputs at consumption. — Each build rejected 15 substitutions, passed 47 focused cases and replayed eight pinned pairs. [T905](calibration/verification.md#t905-results).

## P655 — Check the normalized projection inputs

**Progress** — **1/1 engine tasks complete** (T906). **P0**

- [x] **T906** *(DONE)* T905. Verify the link from each residual through its RMSNorm to Q/K/V and gate/up in Qwen2. Check the registered scale and the observed precision conversions. Reject bypasses without changing scalar work. — Both builds rejected all 18 substitutions and passed the 65 Qwen2 cases. [T906](calibration/verification.md#t906-results).

## P656 — Verify the shared decoder path

**Progress** — **1/1 engine tasks complete** (T907). **P1**

- [x] **T907** *(DONE)* T906. Compare Llama and Mistral against the measured contract on both builds. Share the proven checks and exercise residual, angle, rotation, normalization and SDPA substitutions on the original layers. — All 195 substitution and recovery cases and 14 adjacent tests passed per build. [T907](calibration/verification.md#t907-results).

## P657 — Reconcile full-depth results

**Progress** — **1/1 engine tasks complete** (T908). **P1**

- [x] **T908** *(DONE)* T904–T907. Replay the 17 affected public pairs with late-layer changes and restoration. Compare all 69 clean pairs, public field matrix and compute exports with T902. Run regression gates on both builds and reassess open fields from available independent evidence. — Both builds rejected 34 live edits and 12,332 graph or counter edits. All 12 files reproduced T902. [T908](calibration/verification.md#t908-results).


## P658 — Check decoder output projections

**Progress** — **1/1 engine tasks complete** (T909). **P0**

[T908](calibration/verification.md#t908-results) exposed 18 undetected
overlapping inputs. Follow the SDPA result through its transpose,
optional copy and head merge. Require the MLP product and final norm
at their respective consumers. Check origin even when a replacement
has the correct layout. Keep these checks on the three proven families.

- [x] **T909** *(DONE)* T908. Reject overlap and lost provenance at the attention output, MLP down projection and logits head. Restore clean inputs, repeat the 17 pinned pairs and compare the 69-pair compute reports on both builds. — Both builds rejected 54 synthetic and 34 public edits. All 4,604 Python test IDs passed per build. [T909](calibration/verification.md#t909-results).


## P659–P663 design and acceptance

On 623e35a, both [T909 environments](calibration/verification.md#priorities-after-t909)
accepted 22 single changes with unchanged expanded products. Multiply
the final SDPA scale by two, invert the final boolean mask or advance
the RoPE position by one in Qwen2, Llama and Mistral. Bypass either
last head norm in dense Qwen3. Repeat in prefill and cached decode.

Use the existing full-depth replay and its observed tensor identities.
Derive the contract from the measured request, head width and layer
configuration. For a prefix of five the next query starts at five,
and key five is visible. A sliding window of three admits keys three
through five. Check mask construction without allocating dense CPU
attention matrices. Test clean inputs, changed and missing evidence,
then restoration. Keep prefix setup outside measured decode, preserve
protocols and never promote fields from unchanged counters alone.

## P659 — Check effective attention settings

**Progress** — **1/1 engine tasks complete** (T910). **P0**

- [x] **T910** *(DONE)* T909. Check SDPA scaling against the query width, inference dropout and causal mode with explicit masks on every original layer. Exercise both builds and grouped heads. — Both builds passed 54 checks including 18 late-layer changes and recovery. [T910](calibration/verification.md#t910-results).

## P660 — Check positions at rotary lookup

**Progress** — **1/1 engine tasks complete** (T911). **P0**

- [x] **T911** *(DONE)* T910. Bind the live rotary tables to the request positions and frequency source. Reject shifted positions even at identical cache lengths. Include prefill, batched decode, lost provenance and clean restoration. — Each build rejected 36 edits and passed all 60 batched position and layout checks. [T911](calibration/verification.md#t911-results).

## P661 — Verify the SDPA mask from request geometry

**Progress** — **1/1 engine tasks complete** (T912). **P0**

- [x] **T912** *(DONE)* T911. Verify causal and sliding visibility, padding input and the mask consumed by SDPA. Reject changed bounds, substituted masks and missing evidence in both modes. Test a window smaller than the prefix. — Each build passed 109 checks, including 46 mask edits and restoration. [T912](calibration/verification.md#t912-results).

## P662 — Extend the measured checks to dense Qwen3

**Progress** — **1/1 engine tasks complete** (T913). **P1**

- [x] **T913** *(DONE)* T912. Probe the five pinned dense Qwen3 pairs. Verify the Q and K split, per-head RMSNorm and transpose into rotary. Exercise equal and grouped heads, FP32 and reduced precision. Keep MoE paths separate. — Both builds passed 139 cases and rejected and restored all 20 pinned Qwen3 substitutions. [T913](calibration/verification.md#t913-results).

## P663 — Reconcile public replays and field evidence

**Progress** — **1/1 engine tasks complete** (T914). **P1**

- [x] **T914** *(DONE)* T910–T913. Mutate and restore all 22 affected pairs. Compare the 69 paired requests, public matrix and compute exports to T908 in both environments, run regression gates and review unresolved fields against available evidence. — Both builds rejected all 132 live changes and 12,332 graph or counter edits. The twelve files reproduced T908. [T914](calibration/verification.md#t914-results).


## P664 — Extend the FP64 attention reference

**Progress** — **1/1 engine tasks complete** (T915). **P0**

[T914](calibration/verification.md#t914-results) reproduced two gaps
in the synthetic reference. Derive Qwen2 head width from hidden size
and head count when omitted. Use nonzero Q/K/V biases. Apply Mistral's
uniform three-token window to both attention probabilities and the
retained cache. Use the existing independent full-prefix computation.
Test below, at and above the eviction boundary, multi-token chunks,
exported steps and actual eager history handed to consecutive exports.

- [x] **T915** *(DONE)* T914. Add Qwen2 and Mistral to the offline numerical audit. Detect dropped biases, illegal key visibility, shifted decode positions and missing cache evidence. Reproduce the previous 50 profiles in both builds and keep synthetic results separate from public fields. — Both builds reproduced all 50 prior profiles and passed 12 new ones with 266 tensor comparisons. [T915](calibration/verification.md#t915-results).


## P665–P669 design and acceptance

On 65dce26 the [T915 probes](calibration/verification.md#priorities-after-t915)
left Qwen2, Mistral and dense Qwen3 outside the precision tests.
Replaying seeds 717–719 with nonzero Qwen2 biases on both builds also
showed that erasing the first query can pass every BF16 cache and
logit check for Qwen2 and Mistral. Measure the query entering the
score product against the full-prefix rotary calculation. Use the
existing CPU eager 4 + 1 + 1 sequence and independent FP64 weights.

Freeze the following maximum absolute and relative L2 limits in
units of requested dtype epsilon before opening seeds 720–722.
Apply the [T717 rule](calibration/verification.md#t717-results) to
the largest calibration error across query, cache and logits, rounding
twice each maximum up to a power of two. Do not tune on holdouts.

| Family | FP32 | BF16 | FP16 |
| --- | --- | --- | --- |
| Qwen2 | 4, 4 | 2, 2 | 1, 2 |
| Mistral | 4, 4 | 1, 2 | 1, 2 |
| Dense Qwen3 | 16, 4 | 8, 2 | 8, 2 |

For padded requests, put nonzero IDs behind a left pad in row zero
and a gap before the last two steps in row one. Count real tokens
from different position offsets. A three-slot causal window sees
the masked key on the first decode but must assign it zero probability.
Retain two physical slots, including any masked one. An exported
prefill takes no positions. Use its native range and supply explicit
decode positions. In greedy generation the current Mistral check
rejects even a clean prefill because it expects three retained slots.
Use unpadded, independently recomputed rows through the eighth token.
Keep the 62 original numerical profiles, public protocols and real
model denominators separate from all new synthetic evidence.

## P665 — Calibrate dense decoder precision

**Progress** — **1/1 engine tasks complete** (T916). **P0**

- [x] **T916** *(DONE)* T915. Exercise nonzero Qwen2 biases, Mistral eviction and Qwen3 norms on both builds. Check actual operator dtypes, positions, both layers of KV and logits. Test held-out K erasure, unavailable cache and restoration under the frozen limits. — Both builds passed 111 tests, including 405 new clean holdout comparisons and 81 detected K faults. [T916](calibration/verification.md#t916-results).

## P666 — Verify queries at the score product

**Progress** — **1/1 engine tasks complete** (T917). **P0**

- [x] **T917** *(DONE)* T916. Compare both live post-rotary queries with the FP64 reference at all three stages. Reject missing or duplicate observations and test separate Q and V erasures on holdouts. Quantify cache and logits blind spots. — Each build passed 567 holdout comparisons and detected all 162 Q and V faults across the three stages. [T917](calibration/verification.md#t917-results).

## P667 — Verify mixed padding across window eviction

**Progress** — **1/1 engine tasks complete** (T918). **P0**

- [x] **T918** *(DONE)* T917. Add padded Qwen2 and Mistral eager fixtures. Cover prefixes two, three and five plus chunked decode. Check visibility, row positions, cache retention and missing evidence with one change at a time. — Both builds passed 49 selected tests and all eight padded fault and restoration controls. [T918](calibration/verification.md#t918-results).

## P668 — Replay padded SDPA exports

**Progress** — **1/1 engine tasks complete** (T919). **P1**

- [x] **T919** *(DONE)* T918. Check direct replay and native cache handoff through two exported steps. Detect live mask, position and history changes. Include padded cases in the offline report and compare all T915 profiles and configuration digests twice per build. — Both builds repeated 74 profiles exactly, including 266 new padded comparisons. All ten export edits were detected. [T919](calibration/verification.md#t919-results).

## P669 — Verify the greedy context boundary

**Progress** — **1/1 engine tasks complete** (T920). **P1**

- [x] **T920** *(DONE)* T919. Verify Qwen2 and Mistral generation in both batch orders through the final pending token. Test wrong retention and swapped state. Run regression gates and review the available independent evidence for open public checks. — Both builds passed 22 boundary checks and 1,524 regression tests. All 74 profiles matched T919. Public counts were unchanged. [T920](calibration/verification.md#t920-results).


## P670–P671 design and acceptance

The [T920 probes](calibration/verification.md#priorities-after-t920)
show two additional gaps in the same CPU precision check. Use the
existing 4 + 1 + 1 request. For Llama the T717 limits also bound
the rotated queries. For the other three fixtures apply the live
mask before scoring and compare only valid positions in each tensor.
A cached Mistral key represents the suffix of the physical request,
even when one of the last two slots is padding. Preserve all raw
tensor shape checks before filtering.

Both builds gave the following limits from seeds 717–719 using the
T916 rule. Freeze before evaluating the additional observations on
720–722. Retain the existing full-context thresholds.

| Family | FP32 | BF16 | FP16 |
| --- | --- | --- | --- |
| Llama | 4, 4 | 2, 2 | 1, 2 |
| Padded Qwen2 | 2, 4 | 2, 2 | 1, 2 |
| Padded Mistral | 4, 4 | 1, 2 | 1, 2 |
| Mixed-window Qwen3 | 16, 4 | 8, 2 | 8, 4 |

## P670 — Check Llama score inputs

**Progress** — **1/1 engine tasks complete** (T921). **P0**

- [x] **T921** *(DONE)* T920. Compare both live Llama queries at all three steps. Retain the original T717 bounds and K controls. Require the direct Q and V checks to catch projection erasures on the holdouts. — Both builds detected all 54 Q and V faults including nine BF16 stages missed by KV and logits. [T921](calibration/verification.md#t921-results).

## P671 — Align padded precision measurements

**Progress** — **1/1 engine tasks complete** (T922). **P0**

- [x] **T922** *(DONE)* T921. Verify the actual mask and shifted positions for padded Qwen2, Mistral and mixed-window Qwen3. Check valid query, cache and logit values against FP64. Exercise a hidden key becoming visible, lost slots and Q/K/V erasures. Recheck both builds and the offline reports. — Both builds passed 436 attention tests with 567 clean padded holdout comparisons and 243 detected projection errors. [T922](calibration/verification.md#t922-results).


## P672 — Verify the softmax input

**Progress** — **1/1 engine tasks complete** (T923). **P0**

The [T922 probe](calibration/verification.md#t922-results) missed a
doubled attention scale at every BF16 stage in three families.
For the seven dense CPU eager fixtures, match the actual score product
to the input of FP32 softmax after multiplying by the inverse square
root of the head width in the observed precision. Use the independent
full-prefix visibility pattern. Ignore padded queries and require
zero probability for forbidden keys on valid rows. Keep the original
FP64 limits and restrict this exact operation check to the measured path.

- [x] **T923** *(DONE)* T922. Detect changed scaling and leaked padding, distinguish missing and duplicate softmax calls, then repeat clean cases on both builds. Preserve the T919 reports and prior regression controls. — Both builds detected all 252 scale edits, restored 42 clean chains and passed all 453 attention tests. [T923](calibration/verification.md#t923-results).


## P673–P677 design and acceptance

Follow the [T923 review](calibration/verification.md#priorities-after-t923).
At ee9c654 both export setup and initial reference history force FP32.
On both builds, a seed 717 CPU probe with low precision instead reached
two live ATen SDPA calls per export. Qwen2 used head width 12 and
Mistral 16. Both returned the requested dtype. The boolean mask,
scale, Q/K/V and context are observable. Internal accumulation and
softmax remain unmeasured.

Use both padded T919 fixtures with two rows. Compare 7 + 1 + 1
(direct, logits-only prefill) and 3 + 2 + 3 + 1 + 1 (last two steps
exported). The latter must carry the actual native tensors forward.
Check physical lengths before filtering, including Mistral's two
retained slots versus three attended slots. Recompute each prefix
in FP64 from the original FP32 weights. Preserve the FP32 report.

DeepSeek-V2 and V3 score inputs concatenate six unchanged features
and eight rotary features in these fixtures. Check them independently
in the eager 4 + 1 + 1 request, separating V2 adjacent pairs, V3
rotation conventions and direct versus compressed projection.
Keep the existing MoE routing and cache checks.

Use seeds 717–719 to calibrate each new measurement in both builds.
Freeze the next power of two at or above twice the maximum error
in dtype epsilon units, independently for absolute and relative L2.
Commit bounds before inspecting 720–722. Report any holdout failure
without tuning on it. Treat missing observations as unavailable
and incompatible observations as conflicts. Scope is synthetic CPU
only. Keep public evidence, protocols and downstream cards separate.

## P673 — Measure low precision export handoffs

**Progress** — **1/1 engine tasks complete** (T924). **P0**

- [x] **T924** *(DONE)* T923. Replay both BF16 and FP16 paths. Check native probabilities, logits and cache outputs against FP64, including cache identity, dtype, missing evidence and malformed lengths. Collect calibration errors. — Both builds passed 30 tests and matched all 504 calibration measurements. [T924](calibration/verification.md#t924-results).

## P674 — Inspect the live SDPA call

**Progress** — **1/1 engine tasks complete** (T925). **P0**

- [x] **T925** *(DONE)* T924. Verify both layers' real Q/K/V, context, scale and key visibility in the exported program. Exercise missing, extra and altered calls. Freeze calibration bounds. — Both builds matched 984 measurements and rejected all four edits. Frozen bounds precede T926. [T925](calibration/verification.md#t925-results).

## P675 — Challenge the export bounds

**Progress** — **1/1 engine tasks complete** (T926). **P0**

- [x] **T926** *(DONE)* T925. Run untouched holdouts and isolated projection and cache corruptions. Confirm clean restoration and repeat the 74 FP32 profiles on both builds. — Both builds passed 984 held-out comparisons, located 120 edits and reproduced the original 74 profiles. [T926](calibration/verification.md#t926-results).

## P676 — Separate MLA query channels

**Progress** — **1/1 engine tasks complete** (T927). **P1**

- [x] **T927** *(DONE)* T926. Identify the real score product in each eager MLA layer. Measure unrotated and rotated query errors separately in FP32, BF16 and FP16. Test layout and missing evidence and freeze limits. — Both builds passed 98 tests and agreed on 1,701 calibration measurements across seven fixtures. [T927](calibration/verification.md#t927-results).

## P677 — Challenge MLA channel checks

**Progress** — **1/1 engine tasks complete** (T928). **P1**

- [x] **T928** *(DONE)* T927. Validate holdouts and per-channel changes, retaining the original MoE observations. Recheck both environments, document regression scope and reassess pending public evidence. — Each build passed 1,701 holdout measurements and found all 378 changed query blocks. The public matrix remains unchanged. [T928](calibration/verification.md#t928-results).


## P678 — Check expanded MLA keys

**Progress** — **1/1 engine tasks complete** (T929). **P0**

The [T928 probe](calibration/verification.md#t928-results) missed all
126 BF16 edits to expanded keys. Observe the second operand of the
same live score product as the query. Check its transposed shape
against the independently expanded FP64 key. Compare the per-head
non-rotary and shared rotary features separately. Retain the existing
compressed-state, query and scaling checks.

Using both builds on seeds 717–719, the seven fixtures gave identical
bounds under the [T927 rule](calibration/verification.md#t927-results)
except for the one BF16 row specified below. Freeze before 720–722.

| Dtype | Unrotated K | Rotary K |
| --- | --- | --- |
| FP32 | 1, 4 | 2, 4 |
| BF16 | 0.5, 2 | 1, 2 (0.5, 2 for `mla_rank`) |
| FP16 | 0.5, 2 | 1, 2 |

- [x] **T929** *(DONE)* T928. Verify actual expanded keys across the seven fixtures. Reproduce both previously missed edits, keep their sibling channels intact, check independent holdouts and repeat the affected regressions on both builds. — Each build passed 756 held-out measurements and detected all 252 changed key blocks, including the original 126 misses. [T929](calibration/verification.md#t929-results).


## P679–P683 design and acceptance

Start with the [T929 priorities](calibration/verification.md#priorities-after-t929).
At d1f3c7a low precision export requests reject all MLA fixtures.
A seed 717 CPU probe on both builds observed two real SDPA calls
per export with Q/K width 14, V/context width 10, four heads, a
boolean mask and scale 1/sqrt(14). The cache has one head with
12 latent and eight shared rotary features. The largest observed
absolute error exceeded two FP16 epsilons in the native handoff.
Keep the padded GQA bounds and the eager 4 + 1 + 1 checks intact.

Reuse the existing FP64 prefixes, ATen observations and two requests.
Check both rows for 7 + 1 + 1 with reference-derived first history
and 3 + 2 + 3 + 1 + 1 with actual native history. Split real Q/K
into six unrotated and eight rotary features only after validating
the complete shape. Keep V and context separate from stored states.
Calibrate each fixture and dtype on 717–719 in both builds. Separate
the high-amplitude latent states from the remaining measurements.
For each group, freeze absolute and relative L2 limits independently
at the next power of two at or above twice the maximum in dtype
epsilon units. Commit before opening 720–722 for that fixture.
Report holdout failures without tuning. Missing evidence is unknown.

Limit this work to offline synthetic tests. Keep the 74 FP32 profiles,
public decisions and protocols unchanged. Routed export checks need
separate evidence of stable expert selection across precisions.

## P679 — Verify exported rank and interleaved MLA

**Progress** — **1/1 engine tasks complete** (T930). **P0**

- [x] **T930** *(DONE)* T929. Measure both paths on DeepSeek-V3 `mla_rank_pairs` in BF16 and FP16. Check call geometry, cache identity and incomplete observations. Freeze independent export limits. — Both builds agreed on 684 calibration measurements and passed 37 tests. The bounds are frozen for T931. [T930](calibration/verification.md#t930-results).

## P680 — Challenge live MLA operands

**Progress** — **1/1 engine tasks complete** (T931). **P0**

- [x] **T931** *(DONE)* T930. Run untouched holdouts and isolated edits to both blocks of Q and K, V, mask and scale. Confirm the failing stage, layer and role and restore each chain. — Both builds passed 684 held-out measurements and located 84 changes across 12 chains. [T931](calibration/verification.md#t931-results).

## P681 — Test compressed cache continuity

**Progress** — **1/1 engine tasks complete** (T932). **P0**

- [x] **T932** *(DONE)* T931. Probe whether a one-step representable change to a retained latent or rotary value can evade the numerical limits. If reproduced, require exact retention of the supplied history in both decode returns and challenge both layers. — Each build detected all 16 previously missed changes and reproduced the 74 FP32 profiles. [T932](calibration/verification.md#t932-results).

## P682 — Cover dense MLA projection and rotation variants

**Progress** — **1/1 engine tasks complete** (T933). **P1**

- [x] **T933** *(DONE)* T932. Probe V2 adjacent pairs and the other three V3 projection and rotation combinations. Check each supported layout and freeze its limits independently. Record any unavailable path. — All 2,736 calibration measurements agreed on both builds and 3,336 prior measurements stayed unchanged. [T933](calibration/verification.md#t933-results).

## P683 — Recheck dense MLA coverage

**Progress** — **1/1 engine tasks complete** (T934). **P1**

- [x] **T934** *(DONE)* T933. Validate the new holdouts and changed operands, repeat nearby regressions and the FP32 report on both builds, and reassess the outstanding public evidence. — Both builds passed 3,420 held-out measurements across five fixtures, 180 mutation checks, 5,434 Python tests and 93 Rust tests each. Public evidence is unchanged. [T934](calibration/verification.md#t934-results).

## P684–P688 design and acceptance

At 01ecca2 both Transformers builds reject BF16 native DeepSeek-V3
MoE at `prefill.router_logits_1`. Seed 717 shows FP32 router logits
and weights. Live exports have three top-k operations, two indexed
expert matrices consumed by batched products and FP32 scaling. The
current SDPA checks cannot tell whether those experts actually run.

Use the existing tiny `moe` and `moe_raw` fixtures, random correction
bias and FP64 all-expert reference. Verify discrete selections exactly,
preserve each pairing through both projections and check the weights
applied to the projected outputs. Distinguish a missing observation
from a conflict. Restrict low precision to the existing CPU requests
7 + 1 + 1 and 3 + 2 + 3 + 1 + 1. Keep FP32 reports, public decisions
and protocols unchanged.

Calibrate on seeds 717–719 on both builds per fixture and input dtype.
Separate latent, router (logits and weights), expert outputs and the
remaining floating measurements. Freeze absolute and relative L2
limits independently at the smallest power of two covering twice the
maximum in input epsilon units. Commit before running seeds 720–722.
Record any changed selections or holdout failures without retuning.

## P684 — Verify native mixed precision routing

**Progress** — **1/1 engine tasks complete** (T935). **P0**

- [x] **T935** *(DONE)* T934. Check FP32 routing and int64 expert sets with BF16 and FP16 expert outputs. Challenge dtype, missing evidence and dispatch. — Both builds passed 37 tests, including exact selections for 192 tokens. [T935](calibration/verification.md#t935-results).

## P685 — Trace actual batched expert consumption

**Progress** — **1/1 engine tasks complete** (T936). **P0**

- [x] **T936** *(DONE)* T935. Observe final top-k, both matrix selections, batched products and applied weights. Require aligned experts and compare the live route with FP64. Reject missing and duplicate observations. — Four live block exports per build verified both projections, scales and 40 missing or duplicate controls. [T936](calibration/verification.md#t936-results).

## P686 — Calibrate routed MLA exports

**Progress** — **1/1 engine tasks complete** (T937). **P0**

- [x] **T937** *(DONE)* T936. Measure both requests and normalization policies on 717–719, check selection stability, then freeze bounds for supported paths. — Both builds reproduced 1,728 calibration measurements and 456 exact token selections. Limits are frozen. [T937](calibration/verification.md#t937-results).

## P687 — Validate untouched routing holdouts

**Progress** — **1/1 engine tasks complete** (T938). **P1**

- [x] **T938** *(DONE)* T937. Run 720–722 against frozen bounds and exact selections. Diagnose any close cutoffs and retain reproducible failures. — Both builds passed all 1,728 holdout measurements and 456 selections without changing the limits. [T938](calibration/verification.md#t938-results).

## P688 — Challenge exported dispatch and review coverage

**Progress** — **1/1 engine tasks complete** (T939). **P1**

- [x] **T939** *(DONE)* T938. Change live expert IDs, matrices and weight alignment separately. Verify stage attribution, recovery, adjacent regressions and outstanding public evidence. — Both builds detected 28 graph edits and 72 one-step changes, with 5,531 Python and 93 Rust tests passing each. [T939](calibration/verification.md#t939-results).

## P689–P693 design and acceptance

At da0e9a7 both builds reject low precision `qwen3_window` exports.
An isolated seed 717 probe found four decode slots in layer 0 and
eight to ten in layer 1. A one-step change to a masked retained key
escaped the Qwen2 checks. The same change to a single expanded head
escaped the Mistral checks. Numerical tolerance cannot establish that
a copy was exact.

Keep the existing synthetic CPU fixtures and FP64 full-prefix reference.
For grouped attention compare repeated heads and the physical decode
history including gaps. A four-token window presents three cache
slots after eviction. A full layer grows by one. Check the two existing
requests (7 + 1 + 1 and 3 + 2 + 3 + 1 + 1) in BF16 and FP16. Measure
normalized Q/K including stored keys separately from other values.
For each dtype and group use the smallest power of two covering twice
the maximum in input epsilon units, independently for absolute and
relative L2 error across both builds on seeds 717–719. Commit these
limits before testing 720–722. Preserve failures without retuning.

Probe the exported MoE sum after weighting with a one-step edit.
Extend the existing observation only if the current checks miss it.
Preserve prior numerical limits, the FP32 CLI, protocols and public
decisions. Check pinned local evidence before reporting coverage.

## P689 — Verify physical grouped attention copies

**Progress** — **1/1 engine tasks complete** (T940). **P0**

- [x] **T940** *(DONE)* T939. Check repeated heads, forwarded K/V including masked tokens and eviction against live inputs on existing padded exports. Require precise fault locations. — Both builds detected all 16 one-step changes and passed 99 tests. [T940](calibration/verification.md#t940-results).

## P690 — Calibrate mixed window exports

**Progress** — **1/1 engine tasks complete** (T941). **P0**

- [x] **T941** *(DONE)* T940. Verify Qwen3 per-layer cache geometry, masks, positions and actual handoffs. Calibrate and freeze limits for both requests on 717–719. — Both builds reproduced 492 calibration measurements and passed 13 tests. Limits are frozen. [T941](calibration/verification.md#t941-results).

## P691 — Challenge mixed attention on untouched seeds

**Progress** — **1/1 engine tasks complete** (T942). **P0**

- [x] **T942** *(DONE)* T941. Test the frozen bounds on 720–722. Edit live window and full masks, Q/K, grouped heads and retained slots independently. Verify recovery and missing evidence. — All 492 holdout measurements passed per build. Eight live graph edits and 48 cache changes were detected. [T942](calibration/verification.md#t942-results).

## P692 — Check routed reduction after weighting

**Progress** — **1/1 engine tasks complete** (T943). **P1**

- [x] **T943** *(DONE)* T942. Test whether changed weighted terms can evade the logits check. If so, verify the reduction and shared addition at their live operands and compare with FP64 on both routing policies. — Both builds caught 96 edits and passed 360 new branch measurements without changing limits. [T943](calibration/verification.md#t943-results).

## P693 — Verify regressions and review outstanding evidence

**Progress** — **1/1 engine tasks complete** (T944). **P1**

- [x] **T944** *(DONE)* T943. Reconcile both test suites, prior measurements and report digests. Recount public evidence, check local snapshots and rank reproducible remaining gaps. — Both builds passed 5,599 Python and 93 Rust tests. Public coverage is unchanged. A native cache gap was reproduced. [T944](calibration/verification.md#t944-results).

## P694 — Verify native cache retention

At 111ca7b the [T944 probe](calibration/verification.md#t944-results)
shows that the export can faithfully copy an already changed history.
Snapshot low precision native cache tensors before each chunk so an
in-place write cannot alter both sides of the comparison. For a chunk
of length C, check exactly the first max(0, returned length − C) slots
against the preceding physical suffix. Cover masked, full, sliding
and compressed caches, including chunks that evict all history.
Preserve missing evidence errors, numerical bounds and handoff identity.

**Progress** — **1/1 engine tasks complete** (T945). **P0**

- [x] **T945** *(DONE)* T944. Reproduce native retention errors before export, check the surviving suffix and repeat the 24 changes and all supported low precision handoffs on both builds. — Both builds caught 14 in-place and 24 output edits, reproduced 120 handoff reports and passed 5,613 distinct tests. [T945](calibration/verification.md#t945-results).

## P695–P699 design and acceptance

At 93f6182 the [T944 probes](calibration/verification.md#t944-results)
show four unpadded fixtures outside the low precision export checks.
Use the existing two-layer synthetic CPU models, batch two, BF16 and
FP16. Compare the seven-token direct prefill and the three, two,
three native chunks followed by two single-token exports against
the independent full-prefix FP64 reference. Only the direct path
initializes the first decode from reference history.

For each fixture and dtype take the maximum absolute and relative
L2 errors separately across both builds, requests and seeds 717–719
in input epsilon units. Round twice each maximum up to a power of two.
Separate normalized Q/K and cached keys for Qwen3. Freeze all four
sets before opening seeds 720–722. Record any misses without tuning.
Check native handoff identity and physical shapes. In particular,
Mistral retains the last two slots, so both native continuation
chunks replace all prior slots.

All unpadded masks match the all-ones export example. Try replacing
the mask input with a constant. If the numerical checks miss this,
challenge the same graph with a single hidden key and verify exact
visibility at both live SDPA calls. Keep this structural control
separate from calibrated requests. Preserve existing bounds, FP32
reports, public protocols and evidence decisions.

## P695 — Calibrate unpadded grouped attention

**Progress** — **1/1 engine tasks complete** (T946). **P0**

- [x] **T946** *(DONE)* T945. Freeze Llama, Qwen2 and Mistral limits for both requests. Check head widths, positions, full and sliding histories and handoff identity. — Both builds reproduced 1,476 measurements and passed 37 tests. The three sets of limits are frozen. [T946](calibration/verification.md#t946-results).

## P696 — Calibrate full attention Qwen3

**Progress** — **1/1 engine tasks complete** (T947). **P0**

- [x] **T947** *(DONE)* T946. Verify both full layers and freeze separate normalized Q/K bounds, retaining mixed-window coverage and request guards. — Both builds reproduced 492 measurements and passed 25 tests. All four fixtures now have frozen limits. [T947](calibration/verification.md#t947-results).

## P697 — Verify untouched seeds and model-specific faults

At aa8701f, moving one Mistral K or V entry by one representable
step after the two- or three-token chunk escaped all eight checks
at seed 720 on each build. The prior history has already been evicted.
For low precision native chunks, record the incoming tensors just
before the official DynamicCache update. Check the exact surviving
suffix against the returned cache, including full and compressed
cases. Reject missing or repeated observations and retain the
independent FP64 comparison.

**Progress** — **1/1 engine tasks complete** (T948). **P0**

- [x] **T948** *(DONE)* T947. Check 720–722 against the committed limits. Challenge rotary positions, projection biases, window replacement, normalization and missing evidence. Confirm recovery. — Both builds passed 133 tests. All 1,968 holdout measurements met the frozen limits and 22 new cache controls passed. [T948](calibration/verification.md#t948-results).

## P698 — Verify mask dependence on the live graph

**Progress** — **1/1 engine tasks complete** (T949). **P0**

- [x] **T949** *(DONE)* T948. Test a constant mask on direct and handed-off graphs. If missed, verify that hiding a visible key changes the expected rows and leaves adjacent keys and the other batch row unchanged. — Both builds caught all 40 constant masks and passed 20 tests. Restored graphs passed without changing numeric scope. [T949](calibration/verification.md#t949-results).

## P699 — Reconcile results and review evidence

**Progress** — **1/1 engine tasks complete** (T950). **P1**

- [x] **T950** *(DONE)* T949. Reconcile test IDs, prior measurements, FP32 output and saved report digests across both builds. Check local evidence for open public fields and rank the next reproducible gaps. — Both builds passed 5,757 Python and 93 Rust tests, reproduced 240 prior reports and retained all public decisions. [T950](calibration/verification.md#t950-results).

## P700–P701 design and acceptance

At 15f4281 both builds accepted 24 single-step changes in the cache
sequence returned for Mistral attention. The stored two-token suffix
was unchanged. The T949 constant-mask probe also preserved every
numerical report across 70 dense and routed MLA graphs.

Keep the existing native recorder. Before each chunk snapshot all
previous physical slots, including those about to be evicted.
Compare the sequence returned by the official update to this history
followed by the incoming chunk. Check the independently stored suffix
as before. Keep errors distinct for missing evidence, altered reads,
history and writes. Retain the prior numerical measurements.

Reuse the T949 single-key intervention for the five dense and two
routed MLA fixtures. Change only the attention mask, check both
layers, restore the edited graph and repeat. Reconcile the new
test IDs with T950. Leave public decisions unchanged.

## P700 — Verify native cache reads before eviction

**Progress** — **1/1 engine tasks complete** (T951). **P0**

- [x] **T951** *(DONE)* T950. Detect all 24 read-only Mistral edits and test full and compressed paths. Recheck all 168 calibrated native reports. — Both builds detected all 24 changes, passed 73 tests and reproduced all 168 native reports. [T951](calibration/verification.md#t951-results).

## P701 — Verify MLA mask dependence

**Progress** — **1/1 engine tasks complete** (T952). **P0**

- [x] **T952** *(DONE)* T951. Challenge all 70 MLA graphs with the same constant-mask control and reconcile both suites, including native and grouped attention. — Both builds caught all 70 MLA edits and passed 5,805 distinct Python tests. The offline numerical recount covers 336 requests. [T952](calibration/verification.md#t952-results).


## P702–P706 design and acceptance

At 7c19ee2 the default JSON covers 74 FP32 profiles. The T952
low precision recount requires a separate loop. On both builds a
Llama BF16 direct request at seed 717 accepted 34 measurements
after dropping decode.2.sdpa_0.query. Renaming it or replacing
its absolute error with NaN also passed with 35 measurements.

Before reporting a pass, check the named stage outputs against
the two calibrated schedules and two-layer fixture roles. Keep
expert ID equality separate from floating errors. Share the existing
epsilon limits between check_export and the report. Reject malformed
measurements and distinguish an observed disagreement from missing
evidence. Do not change tolerances or infer work inside kernels.

Add a separate offline JSON mode to tests/attention_numerics.py.
Use the 14 calibrated fixtures, BF16 and FP16 and both schedules.
Split seeds 717–719 from 720–722. Retain each request, configuration
digest, build, cache origin, stage measurements and applied limits.
Keep denominators on failure. A missing or conflicting request must
fail the command. Mask interventions remain separate structural tests.
Keep FP32 bytes and both public protocols unchanged.

## P702 — Require complete stage evidence

**Progress** — **1/1 engine tasks complete** (T953). **P0**

- [x] **T953** *(DONE)* T952. Detect missing, replaced or extra fields on grouped, latent and routed paths. Verify both schedules and the original per-stage denominators. — Both builds passed 37 tests and matched all 336 prior field sets. [T953](calibration/verification.md#t953-results).

## P703 — Validate numerical evidence and share limits

**Progress** — **1/1 engine tasks complete** (T954). **P0**

- [x] **T954** *(DONE)* T953. Reject unavailable, invalid and non-finite metrics and incorrect exact markers. Check both sides of every limit class without recalibration. — Both builds passed 42 tests and reproduced 17,544 pairs of bounds. [T954](calibration/verification.md#t954-results).

## P704 — Report each calibrated request

**Progress** — **1/1 engine tasks complete** (T955). **P0**

- [x] **T955** *(DONE)* T954. Add a separate low precision audit with seed splits, request provenance, counts, per-field bounds and exact expert selections. Retain failed cases and their neighbours. — Both builds passed all four tests. Missing limits retained 24 unknown requests. [T955](calibration/verification.md#t955-results).

## P705 — Expose the offline report

**Progress** — **1/1 engine tasks complete** (T956). **P1**

- [x] **T956** *(DONE)* T955. Add an opt-in CLI with strict JSON and exit status. Document reproduction and scope. Compare default output with T919. — Both builds passed 11 tests. Default FP32 JSON matched T919 byte for byte. [T956](calibration/verification.md#t956-results).

## P706 — Reconcile both builds and review remaining gaps

**Progress** — **1/1 engine tasks complete** (T957). **P1**

- [x] **T957** *(DONE)* T956. Compare all 336 requests to T952, independently recount both splits, verify digests, reconcile test IDs and inspect outstanding public evidence. — Both builds reproduced 336 requests and passed 5,840 Python and 93 Rust tests. [T957](calibration/verification.md#t957-results).


## P707 — Check batch positions at native handoff

At 62e5370 both builds accepted all 44 unpadded decode graphs
with swapped position rows in the [T957 probe](calibration/verification.md#t957-results).
The two batch entries have the same position at each export.

Reuse the mask test's live programs and input capture. Move one
row's position independently, keeping tokens and past tensors fixed.
Check both layers and both rows. At the SDPA boundary the rotary
query and current key in the selected row must respond. Keep the
other row and earlier keys unchanged. Test swaps, an ignored input
and restoration. Keep these structural interventions outside the
336 calibrated requests, with no new numerical limits.

**Progress** — **1/1 engine tasks complete** (T958). **P0**

- [x] **T958** *(DONE)* T957. Verify independent row positions on both single-token exports for 11 unpadded fixtures in BF16 and FP16. Reconcile the suite and retain the mask controls. — Both builds caught all 88 edits across 44 graphs and passed 5,862 distinct Python tests. [T958](calibration/verification.md#t958-results).


## P708–P712 design and acceptance

At 47c413f both builds replayed the 12 padded requests at seed 721
unchanged after swapping the two rows of one visible mask column
in all 30 exported programs. Equal values hide the dependency.
The T958 position controls also leave direct decode and padded
handoffs outside their scope. Keep these structural checks separate
from the calibrated reports and public model evidence.

First validate the offline release pins and recheck the unresolved
fields. Reuse captured programs for the structural tests. Perturb one
batch entry at a time, holding all other inputs fixed. At each layer
derive visibility from physical key age, padding and the fixture's
window. Exclude invalid query rows. Check the other batch entry and
the full layer of mixed Qwen3 independently. For rotary positions,
exercise the two ends of the observed range. Require a localized
failure on edited graphs and success after restoration. Keep both
public protocols and the numerical limits unchanged.

## P708 — Recheck pinned model evidence

**Progress** — **1/1 engine tasks complete** (T959). **P0**

- [x] **T959** *(DONE)* T958. Match the cached release digests and declarations, resolve all native-pass configs offline and reconcile remaining fields against T914 in both builds. — Both builds matched 75 pins and resolved 69 configs. All 476 open fields remain. [T959](calibration/verification.md#t959-results).

## P709 — Challenge both rows of padded attention

**Progress** — **1/1 engine tasks complete** (T960). **P0**

- [x] **T960** *(DONE)* T959. Hide a visible key in either row of every padded prefill and decode export. Detect a single swapped column in Qwen2, Mistral and mixed Qwen3 across both dtypes and schedules. — Both builds detected 60 swapped inputs on 30 graphs and passed all 78 focused tests. [T960](calibration/verification.md#t960-results).

## P710 — Verify retained and expired mask columns

**Progress** — **1/1 engine tasks complete** (T961). **P0**

- [x] **T961** *(DONE)* T960. Toggle historical keys independently, including the existing gaps. Verify sliding eviction, the mixed full layer and valid prefill queries with negative and restored controls. — Each build matched 452 toggles including 56 reopened gaps. Only the full Qwen3 layer saw the age-four swap. [T961](calibration/verification.md#t961-results).

## P711 — Complete per-row decode position coverage

**Progress** — **1/1 engine tasks complete** (T962). **P1**

- [x] **T962** *(DONE)* T961. Extend T958 to direct decode and padded native handoffs. Reject position clamping at the observed batch extrema and preserve unchanged rows and history. — Both builds passed 56 cases over 112 decode graphs and caught all 312 row faults. [T962](calibration/verification.md#t962-results).

## P712 — Reconcile structural and numerical coverage

**Progress** — **1/1 engine tasks complete** (T963). **P1**

- [x] **T963** *(DONE)* T962. Check both builds, recount graph and test coverage, compare FP32 and reduced precision reports byte for byte and document remaining limits. — Both builds passed 5,908 Python and 93 Rust tests. Both numerical reports matched byte for byte. [T963](calibration/verification.md#t963-results).


## P713 — Extend per-row mask checks to unpadded exports

The [T963 probe](calibration/verification.md#t963-results) swapped
one untested column in 110 graphs without triggering an error.
Reuse the padded history sweep for all 14 fixtures. Keep the
existing constant-mask control, including its exact prefill
comparison, and exercise both rows at column -3. Verify restored
graphs, compare the observed changes with independent window counts
and reconcile both builds. Keep structural inputs out of calibration.

**Progress** — **1/1 engine tasks complete** (T964). **P0**

- [x] **T964** *(DONE)* T963. Detect the missed column in all 110 unpadded programs and verify historical mask dependence across both rows of all 140 exports. — Both builds caught 220 unpadded row swaps and matched all 2,124 toggles across 140 graphs. [T964](calibration/verification.md#t964-results).


## P714 — Verify live rotary angles

The [T964 control](calibration/verification.md#t964-results)
doubled the effective position step on 44 decode graphs without
breaking per-row Q/K sensitivity. On both builds the fixtures use
FP32 phase inputs to cos and sin or to polar for DeepSeek V2.
Check these live inputs against the requested positions multiplied
by the default inverse frequencies rounded to the fixture dtype.
Use the fixed fixture widths and base independently of the graph.
Retain Q/K checks and the existing numerical limits.

**Progress** — **1/1 engine tasks complete** (T965). **P0**

- [x] **T965** *(DONE)* T964. Verify the angles for both rows at every decode step, detect double steps and missing or wrong phase evidence, then reconcile the two builds. — Both builds caught 88 double-step row faults, matched all 112 graphs and passed 5,910 distinct Python tests. [T965](calibration/verification.md#t965-results).


## P715–P719 design and acceptance

At 2877927 both builds accepted a shared error in DeepSeek V2,
V3 and V3.2. Replacing the second layer's YaRN score scale and
the graph attribute with the unscaled inverse root width still
returned `mla`. Five native public configs use this policy. Also,
the T965 angle tests skip direct prefill and do not observe the
native 3 + 2 + 3 history. Negating the cosine input kept the
sampled BF16 prefill logits unchanged.

First derive the MLA score scale from the complete Q/K width
and the declared all-dimension gain. Keep the rotary amplitude
and indexer scale independent. Compare each native layer and
the existing graph representatives. Then extend the seed 721
phase checks to shared implicit positions and separate native
rows, including gaps. Exercise each change on clean, faulty and
restored inputs. Finally compare tiny V2 and V3 YaRN requests
with the independent FP64 reference and replay both builds.
Keep these fixtures separate from calibrated limits, public
field counts and protocols. Use no trained weights.

## P715 — Derive DeepSeek attention scale independently

**Progress** — **1/1 engine tasks complete** (T966). **P0**

- [x] **T966** *(DONE)* T965. Reject common scale errors in the model and graph for V2, V3 and V3.2 in both modes. Cover default, YaRN, malformed gain and restored neighbors. Recheck the pinned DeepSeek pairs. — Both builds passed 62 tests and 270 pinned layers. All ten shared scale errors failed per build. [T966](calibration/verification.md#t966-results).

## P716 — Check implicit prefill positions

**Progress** — **1/1 engine tasks complete** (T967). **P0**

- [x] **T967** *(DONE)* T966. Check every FP32 phase input on 28 direct prefills. Verify shared physical positions through padding and detect an edited live operand even when logits agree. — Both builds detected all 28 altered prefills with unchanged logits. All 58 selected tests passed. [T967](calibration/verification.md#t967-results).

## P717 — Check native history positions

**Progress** — **1/1 engine tasks complete** (T968). **P0**

- [x] **T968** *(DONE)* T967. Check the live position and phase operands on all 84 eager chunks against independently enumerated rows. Reject an offset, a lost gap and missing observations at the correct stage. — Both builds passed 86 selected tests. All 84 chunks matched and six invisible gap edits failed per build. [T968](calibration/verification.md#t968-results).

## P718 — Compare scaled MLA numerics

**Progress** — **1/1 engine tasks complete** (T969). **P1**

- [x] **T969** *(DONE)* T968. Exercise DeepSeek V2 and V3 YaRN on tiny FP32 native and exported requests. Check independent frequency bands, score gain, caches and logits. Keep current reports and precision limits stable. — Both builds matched 174 FP32 comparisons and ten exports. Maximum absolute error stayed below 7.31e-7. [T969](calibration/verification.md#t969-results).

## P719 — Reconcile both builds

**Progress** — **1/1 engine tasks complete** (T970). **P1**

- [x] **T970** *(DONE)* T969. Replay native public evidence against the pinned graphs, compare saved numerical reports byte for byte, reconcile test IDs and record unresolved fields and follow-up priorities. — Both builds passed 5,956 Python and 93 Rust tests. The 69 native rows and both numerical reports reproduced exactly. [T970](calibration/verification.md#t970-results).


## P720 — Check dense attention score scales

The [T970 edit](calibration/verification.md#t970-results)
passed geometry checks on eight graphs in each build. Both
framework versions set the score scale to the inverse square
root of head width for all four dense rotary families. Enforce
that relation at each original layer. Keep custom multipliers
such as Granite's outside this rule. Confirm the 22 public
pairs, check the shared error and restore all altered values.

**Progress** — **1/1 engine tasks complete** (T971). **P0**

- [x] **T971** *(DONE)* T970. Reject shared scale changes for Llama, Qwen2, Qwen3 and Mistral in both modes. Recheck pinned geometry, custom scales and public evidence on both builds. — Both builds rejected 44 shared edits over 22 pins and passed all 5,964 Python IDs. The native rebuild matched T914. [T971](calibration/verification.md#t971-results).


## P721–P725 design and acceptance

At 7bf7e72, changing numeric zero to false in a live YaRN
`mscale` still passes MLA geometry on V2, V3 and V3.2 in both
builds. Literal config validation already rejects booleans.
The effective and archived paths can skip validation when
one gain is absent, zero or hidden by an explicit amplitude.
Check supplied coefficients before applying framework defaults.
Preserve numeric zero and missing settings. On all five pins
the coefficients coincide, so change them separately in tiny
fixtures. Compare the amplitude ratio and squared score gain
with independent scalar calculations.

For Llama 3, copy only the documented rotary constants and
width from the pinned DeepSeek-R1-Distill-Llama-8B config.
The grouped FP64 reference currently uses only theta. Exercise
all 64 frequencies on short eager and exported paths, edit each
transition band and check individual positions near 8192 on
the rotary module. Keep synthetic controls outside calibrated
precision reports. Use both offline builds, no trained weights
and no new protocol fields. Retain the 476 open fields unless
new evidence directly supports changing them.

## P721 — Reject malformed effective YaRN gains

**Progress** — **1/1 engine tasks complete** (T972). **P0**

- [x] **T972** *(DONE)* T971. Check both optional coefficients before fallback and explicit overrides. Cover omitted, zero, invalid and restored values through factor, graph and native checks. — Both builds passed 54 checks and rejected all five previously missed controls. [T972](calibration/verification.md#t972-results).

## P722 — Separate MLA amplitude and score

**Progress** — **1/1 engine tasks complete** (T973). **P0**

- [x] **T973** *(DONE)* T972. Change each coefficient alone. Verify V2 and V3 native and exported FP32 paths against FP64, including independent amplitude and score edits. Recheck V3.2 geometry and five pins. — Both builds passed 348 new comparisons, 20 exports and the five public pairs. [T973](calibration/verification.md#t973-results).

## P723 — Check Llama 3 grouped numerics

**Progress** — **1/1 engine tasks complete** (T974). **P1**

- [x] **T974** *(DONE)* T973. Model the width-128 three-band grid in the grouped reference. Verify short native and exported requests, cache handoff, probabilities and logits. Reject missing interpolation without changing default fixtures. — Both builds passed 63 comparisons. All six missing interpolation controls failed at the first key. [T974](calibration/verification.md#t974-results).

## P724 — Observe Llama 3 phase inputs

**Progress** — **1/1 engine tasks complete** (T975). **P1**

- [x] **T975** *(DONE)* T974. Check the 29 unchanged, six interpolated and 29 stretched bands at live exported phase inputs. Probe offsets 8191 through 8193 on the rotary module in FP32, BF16 and FP16. Reject missing and edited evidence and confirm the pinned table. — Both builds rejected 30 live edits and matched all three sparse position probes per dtype. [T975](calibration/verification.md#t975-results).

## P725 — Reconcile scaled rotary evidence

**Progress** — **1/1 engine tasks complete** (T976). **P1**

- [x] **T976** *(DONE)* T975. Rebuild native evidence, replay both numerical reports, reconcile test IDs on both builds and document remaining limits and next priorities. — Both builds passed 5,989 Python and 93 Rust tests. Native and numerical reports reproduced exactly. [T976](calibration/verification.md#t976-results).


## P726 — Verify the remaining causal score scales

The [T976 intervention](calibration/verification.md#t976-results)
exposed shared mistakes on 72 graphs from 36 pins. Both
Transformers builds define the same scales. For the supported
causal stacks derive the expected value once, then compare
every active owner before the existing representative check.
Use the explicit attention multiplier for Granite variants,
half the projected head width for Zamba and the reciprocal of
the square root for Falcon. Preserve the DeepSeek gain and
use the inverse root of head width elsewhere. Keep the
existing family and layer selection. Check the clean, edited
and restored paths on both builds and preserve the evidence
schema and field totals.

**Progress** — **1/1 engine tasks complete** (T977). **P0**

- [x] **T977** *(DONE)* T976. Reject common score changes for the remaining supported SDPA owners, including folded, packed and hybrid cases. Recheck all 63 pinned pairs and the native matrix. — Both builds rejected all 126 edited graphs across 2,174 attention layers and passed all restorations. [T977](calibration/verification.md#t977-results).


## P727 — Isolate Llama 3 phase rounding at high positions

The [T977 experiment](calibration/verification.md#t977-results)
found that a high absolute offset amplifies FP32 frequency
rounding. Add a separate numerical control for the observed
FP32 operation order. Derive its grid from constants, check
against the analytic bands and compare eager keys, values,
probabilities and logits to the otherwise FP64 computation.
Keep the ideal reference, pass thresholds and frozen reports
unchanged. Test short rows only, without allocating a long
context or claiming checkpoint accuracy.

**Progress** — **1/1 engine tasks complete** (T978). **P1**

- [x] **T978** *(DONE)* T977. Exercise 7 + 1 + 1 tokens at offsets 0, 8188 and 131063 on both builds. Detect an altered interpolation without reading the model buffer as the answer. Record the two reference scopes separately. — Both builds passed 63 comparisons, rejected three altered grids and reconciled 5,992 Python test IDs. [T978](calibration/verification.md#t978-results).


## P728–P732 design and acceptance

At `39cc20f` both offline builds accepted a Llama 3 graph
with a boolean low frequency factor and a rotary module
with a boolean gain. Both also accepted one representable
step of drift in retained FP32 keys on Llama 3, padded
Qwen2, mixed Qwen3 and Mistral. Close these gaps before
testing the [T978 priorities](calibration/verification.md#priorities-after-t978).

Use the existing typed comparison for rotary settings and
the existing cache observations for decode. For ten tokens,
start the far row at 131062 so its last position is 131071.
Keep absolute positions separate from the physical cache
length. Use the T978 FP32 operation order inside the FP64
reference only in the offset tests. Measure low precision
on disjoint seeds before deciding on limits. Retain the
current protocol, offline inputs and public denominators.

## P728 — Compare typed rotary evidence

**Progress** — **1/1 engine tasks complete** (T979). **P0**

- [x] **T979** *(DONE)* T978. Reject boolean substitutions in graph settings, the rotary owner's configuration and the live gain. Preserve numeric equivalents and check missing evidence, restoration and pinned graphs in both modes. — Both builds passed 54 tests and rejected all 12 edits to the pinned pair. [T979](calibration/verification.md#t979-results).

## P729 — Check exact retained decoder history

**Progress** — **1/1 engine tasks complete** (T980). **P0**

- [x] **T980** *(DONE)* T979. Compare copied K/V entries exactly at both FP32 decode steps, including masked slots and the surviving tail after sliding eviction. Exercise one-step drift, missing outputs, full history and MLA controls. — Both builds passed 80 tests and rejected all eight new one-step edits. [T980](calibration/verification.md#t980-results).

## P730 — Verify high-offset exported decode

**Progress** — **1/1 engine tasks complete** (T981). **P1**

- [x] **T981** *(DONE)* T980. Hand native chunks of 3 + 2 + 3 tokens to two single-token exports. Check independent positions, live phases, per-head Q/K changes, retained history, cache writes and logits. Reject graph edits and replay restored graphs. — Both builds passed 309 comparisons, rejected six row swaps and passed 100 selected tests. [T981](calibration/verification.md#t981-results).

## P731 — Measure scaled low precision separately

**Progress** — **1/1 engine tasks complete** (T982). **P1**

- [x] **T982** *(DONE)* T981. Measure native BF16 and FP16 offsets against ideal and rounded phases on two disjoint seed sets. Separate phase error from decoder error, check evidence coverage and leave uncalibrated exports disabled. — Both builds reproduced 5,040 measurements and passed 116 selected tests. [T982](calibration/verification.md#t982-results).

## P732 — Reconcile the high-offset checks

**Progress** — **1/1 engine tasks complete** (T983). **P1**

- [x] **T983** *(DONE)* T982. Rebuild the native evidence, compare both saved numerical reports, reconcile both test collections and document the limits, outstanding fields and next priorities. — Both builds passed 6,081 Python and 93 Rust tests and reproduced the three baselines. [T983](calibration/verification.md#t983-results).


## P733 — Verify the frequency source on split-half paths

The [T983 experiment](calibration/verification.md#t983-results)
found 120 accepted dtype changes among 244 interventions.
Use the existing live position product check for known
split-half policies. Verify the direct Bamba prefill range
and OLMo 3's named grids while preserving its full-model
layer selection check. Keep unsupported policies and stacks
without rotary attention outside this change.

**Progress** — **1/1 engine tasks complete** (T984). **P0**

- [x] **T984** *(DONE)* T983. Reject coordinated BF16 and FP16 frequency substitutions, missing buffers and changed position products. Check both modes on dense, routed, partial and mixed stacks. Recheck all 63 public SDPA pairs, the native matrix and adjacent regressions in both environments. — Both builds rejected all 720 edits, passed all restorations and reconciled 6,091 Python tests. [T984](calibration/verification.md#t984-results).


## P734–P738 design and acceptance

At `e3bfeca` both builds prepare FP32 meta frequency buffers
for BF16 and FP16 Llama 3 decode. Replacing those buffers
with tensors from a cast model can erase evidence about
the constructor. T982 measured eager execution only.
The ordinary low-precision export check rejects this fixture.

Follow the [T984 priorities](calibration/verification.md#priorities-after-t984).
Check the meta declaration before assigning any buffers.
Use identical synthetic parameters for both constructors.
Feed the actual cache from 3 + 2 + 3 native tokens into
two single-token CPU exports at physical lengths 8 and 9.
Keep ideal FP64 phases and independently rounded phases
separate. Compare adjacent positions at several offsets
with sparse positions ending at the same token. Derive
scores from observed Q/K and scale, without claiming to
observe the fused kernel's internal accumulation.

Use seeds 741–743 for calibration and reserve 744–746
for validation after freezing bounds. Do not loosen limits
on validation failures. Keep T919, T957, public fields and
protocols unchanged. Revisit public field counts only with
new evidence from the pinned releases.

## P734 — Verify the scaled decoder's declared grid

**Progress** — **1/1 engine tasks complete** (T985). **P0**

- [x] **T985** *(DONE)* T984. Check the FP32 meta grid before materialization and the resulting live grid for each initialization. Reject missing, malformed and substituted evidence and pass restored controls in both builds. — Both builds passed 107 tests and rejected all four declaration edits. [T985](calibration/verification.md#t985-results).

## P735 — Measure the exported low-precision handoff

**Progress** — **1/1 engine tasks complete** (T986). **P0**

- [x] **T986** *(DONE)* T985. Compare both single-token exports at starts 0, 8188 and 131062 with the two references. Check phase inputs, complete observation sets, exact history, new writes and logits. Preserve the ordinary request guard. — Both builds passed 19 tests and measured all 47 fields per reference on 12 requests. [T986](calibration/verification.md#t986-results).

## P736 — Compare widely separated keys

**Progress** — **1/1 engine tasks complete** (T987). **P1**

- [x] **T987** *(DONE)* T986. Hold tokens, physical lengths and final positions fixed. Compare dense and sparse histories on the same inputs. Measure per-layer scaled scores and logits, check masks and reject single-row interventions. — Both builds reproduced 4,896 measurements and passed 20 selected tests. [T987](calibration/verification.md#t987-results).

## P737 — Validate scaled export bounds

**Progress** — **1/1 engine tasks complete** (T988). **P1**

- [x] **T988** *(DONE)* T987. Establish separate evidence for both construction paths and dtypes on calibration seeds. Test frozen rounded-reference limits and missing or altered measurements before evaluating the held-out seeds. Retain ideal-phase diagnostics. — All 48 held-out requests passed frozen limits on both builds. All 9,792 measurements matched. [T988](calibration/verification.md#t988-results).

## P738 — Reconcile numerical and public coverage

**Progress** — **1/1 engine tasks complete** (T989). **P1**

- [x] **T989** *(DONE)* T988. Reproduce the existing reports, reconcile test IDs in both environments, document reproducible measurements and distinguish synthetic controls from the remaining public evidence gaps. — Each build passed all 6,207 Python and 93 Rust tests. The three baselines matched. [T989](calibration/verification.md#t989-results).


## P739 — Restore implicit parent decode positions

Run this correction after T985 and before T986. A fresh
suite on `e3bfeca` rejects both DeepSeek OCR and Unlimited
SVG decode graphs. T984 reused earlier parent test results.
The pinned parent replay builds its position from the cache
length. It has no external position input. Check its exact
range and offset through the same frequency product as
prefill. Keep the public decode input contract for native
models. Recheck both modes and replace the earlier suite
counts with a fresh run.

**Progress** — **1/1 engine tasks complete** (T990). **P0**

- [x] **T990** *(DONE)* T985. Restore both parent decode paths, reject edited cache offsets, range lengths and frequency sources, and recheck native decoder positions on both builds. — Both builds passed 18 tests and rejected six parent graph edits. [T990](calibration/verification.md#t990-results).


## P740–P744 design and acceptance

At `d1c10f4` both DeepSeek YaRN fixtures declare four FP32
frequencies on both builds. Casting the model changes three.
At position 163839 the maximum phase change is 16 radians
for BF16 and 4 for FP16. Rounding the ideal interpolated
frequency just once also misses the constructor by one FP32
step. The existing scaled decode check covers Llama 3 only.
The ordinary attention observer assumes an unscaled score.

Follow the [T989 priorities](calibration/verification.md#priorities-after-t989).
Use the same FP32 parameters in direct and cast models.
Check the FP32 declaration before replacing any buffers.
Verify V2 polar and V3 cosine and sine inputs, the rotary
gain and the separate full-score scale. Compare ideal FP64
phases and independently rounded products on the same CPU
exports. Feed three native chunks of 3, 2 and 3 tokens into
two single-token exports. Check the first read against the
retained history even when shapes and dtypes agree.

Use starts 0, 4092 and 163830 plus a sparse layout ending
at 163839 on both base fixtures. Repeat the high and sparse
layouts for four variants with unequal gains. Calibrate on
seeds 751–753 before evaluating 754–756. Preserve failures
and keep limits fixed on the held-out set. Keep T919, T957
and the public evidence contracts unchanged. Revisit public
field counts only with new independent release evidence.

## P740 — Verify the YaRN grid at construction and replay

**Progress** — **1/1 engine tasks complete** (T991). **P0**

- [x] **T991** *(DONE)* T989. Verify the four-bin declaration and materialized frequencies for both construction paths and both dtypes. Reject missing or edited declarations, grids and phase inputs. Keep the ordinary precision guard. — Both builds passed 60 tests including 24 construction controls. [T991](calibration/verification.md#t991-results).

## P741 — Measure both DeepSeek decode paths

**Progress** — **1/1 engine tasks complete** (T992). **P0**

- [x] **T992** *(DONE)* T991. Reuse the scaled decode comparison for both MLA fixtures and the unequal gains. Check native and exported phases, rotary amplitude, full score scale, compressed histories, expanded operands, scores and logits under both references. — Both builds passed 27 tests with 71 comparisons per MLA reference. [T992](calibration/verification.md#t992-results).

## P742 — Detect a cache from a different construction

**Progress** — **1/1 engine tasks complete** (T993). **P0**

- [x] **T993** *(DONE)* T992. Substitute actual same-shape and same-dtype histories in both directions for Llama 3 and DeepSeek. Locate the first changed read even with a restored return value. Keep clean controls for both layers. — Both builds passed 68 tests including 24 swaps and six single-head edits. [T993](calibration/verification.md#t993-results).

## P743 — Calibrate and validate YaRN error bounds

**Progress** — **1/1 engine tasks complete** (T994). **P1**

- [x] **T994** *(DONE)* T993. Freeze rounded-reference limits from the calibration set. Test missing, malformed and over-limit evidence, run the disjoint holdout, and quantify the effect of position spacing separately from ideal-phase drift. — All 192 held-out cases passed and both builds agreed on 54,528 measurements. [T994](calibration/verification.md#t994-results).

## P744 — Reconcile regression and model coverage

**Progress** — **1/1 engine tasks complete** (T995). **P1**

- [x] **T995** *(DONE)* T994. Recheck both builds with fresh test IDs including OCR and SVG, reproduce the numerical and public baselines, and record remaining gaps and reproducible next steps. — Both builds passed 6,699 Python and 93 Rust tests. T914, T919 and T957 matched. [T995](calibration/verification.md#t995-results).


## P745 — Check the MLA latent input before projection

Run T996 after T994 and before T995. A one-step edit to a
retained latent on the sparse seed 751 request changes the
expanded keys and values on both DeepSeek variants. The
T993 exact check covers the rotary key. Restoring the
returned latent prefix hides the projection edit within
the numerical tolerance on both builds and both dtypes.

For these fixtures both builds expose one four-dimensional
linear input per MLA layer before SDPA. Verify its order,
dtype and exact history against the previous cache and the
new token against the returned latent. Reject missing and
ambiguous observations. Recheck dense, routed and grouped
attention. Preserve the calibrated bounds and field counts.

**Progress** — **1/1 engine tasks complete** (T996). **P0**

- [x] **T996** *(DONE)* T994. Reject a one-step change at the MLA projection input even when the returned history is restored. Confirm diagnostics for absent, extra and altered reads and rerun the clean controls. — Both builds passed 52 cache tests and 330 MLA and routed regressions. [T996](calibration/verification.md#t996-results).


## P746–P750 design and acceptance

At `5251377` the CPU YaRN buffer and a new official module
both pass the FP64 tolerance after a one-step edit to the
live buffer. Both builds still return `mla` on a V3 decode.
The five pinned DeepSeek configurations use 32 frequency
pairs. Rounding the ideal grid once disagrees with the
official FP32 constructor on ten entries. The four-pair
decoder does not exercise the blend between bins 10 and 23.

Follow the [T995 priorities](calibration/verification.md#priorities-after-t995).
Keep the independent FP64 check and require identical static
YaRN tables for comparable CPU observations. Leave meta
values unknown. Use the digest-checked configurations already
in the repository for V2, V2-Lite, V3, R1 and V3.2. Derive
the correction bands by counting rotations over the original
context and reproduce the FP32 rounding before either cast.
Verify all phase inputs and returned coordinates at zero,
around 4096 and through 163839. Perturb one band and restore it.

Rotate fixed synthetic query and key vectors with the official
main attention helpers. Compare adjacent and sparse keys for
the same final query against both ideal relative angles and
independently rounded absolute angles. Calibrate component
and dot product errors on seeds 761–763, freeze limits before
764–766 and record the complete holdout. Keep V3.2 index
selection, checkpoint quality and unmeasured kernels separate.
Recheck public evidence if a digest or native result changes.

## P746 — Detect one-step drift in static YaRN grids

**Progress** — **1/1 engine tasks complete** (T997). **P0**

- [x] **T997** *(DONE)* T995. Reject a changed CPU table or a mutation during reference replay. Preserve meta verification, independent FP64 checks and clean prefill and decode on all three DeepSeek families. — Both builds passed 46 tests including six live and replay interventions. [T997](calibration/verification.md#t997-results).

## P747 — Check all 32 frequency pairs on pinned configurations

**Progress** — **1/1 engine tasks complete** (T998). **P0**

- [x] **T998** *(DONE)* T997. Verify digests, resolved dimensions, gains, correction bounds, FP32 and cast tables, phase inputs and complex or duplicated trigonometric outputs. Exercise one-bin edits, missing evidence and restoration. — Both builds passed 25 cases across five pinned releases and five precision paths. [T998](calibration/verification.md#t998-results).

## P748 — Measure relative rotation at the released width

**Progress** — **1/1 engine tasks complete** (T999). **P0**

- [x] **T999** *(DONE)* T998. Apply official V2, V3 and V3.2 main rotations to fixed vectors and independently reconstruct coordinates and dot products for both position layouts. Reject swapped pairs and wrong histories. — Both builds passed 30 tests and agreed on all 60 FP32 error maxima. [T999](calibration/verification.md#t999-results).

## P749 — Validate error limits on disjoint vectors

**Progress** — **1/1 engine tasks complete** (T1000). **P1**

- [x] **T1000** *(DONE)* T999. Freeze bounds for the rounded reference, reject missing, nonfinite and excessive errors, evaluate all held-out vectors and report ideal drift separately by spacing and construction. — Both builds passed all 60 held-out cases and agreed on 1,440 error maxima. [T1000](calibration/verification.md#t1000-results).

## P750 — Reconcile evidence and regression

**Progress** — **1/1 engine tasks complete** (T1001). **P1**

- [x] **T1001** *(DONE)* T1000. Reconcile fresh test IDs on both builds, check numerical baselines and native public coverage, document limitations and prioritize the next reproducible gap. — Both builds passed 6,861 Python and 93 Rust tests. T914, T919 and T957 matched. [T1001](calibration/verification.md#t1001-results).


## P751 — Check the V3.2 index cutoff

At `07cf811` the [T1001 experiment](calibration/verification.md#v32-index-selection-experiment)
changed one of 2048 selected slots on both Transformers builds
and both low dtypes. The existing identity-phase control cannot
detect the split-half rotation at this cutoff.

Use the pinned V3.2 indexer and a single active head. Set all
projection entries explicitly and use a two-coordinate,
zero-mean input to LayerNorm. Compute the normalized keys and
the final score in closed form. Check the first three cache
entries, the repeated nonrotary history, the appended key and
all 2049 scores before top-k. Compare selected physical sets
without imposing an order among the 2047 tied leaders. Keep
the third-party kernel costs and checkpoint accuracy unknown.

**Progress** — **1/1 engine tasks complete** (T1002). **P0**

- [x] **T1002** *(DONE)* T1001. Reproduce the cutoff under both table paths, reject changed scores that preserve ranking, swapped physical IDs and missing observations. Verify restoration and reconcile the expanded suite. — Both builds passed all four cutoff cases and 6,865 unique Python tests. [T1002](calibration/verification.md#t1002-results).


## P752–P756 design and acceptance

Follow the [T1002 priorities](calibration/verification.md#priorities-after-t1002).
At `711bede`, a compact rank is also a physical column in every
full-budget YaRN example. Returning ranks directly would pass.
Insert two pads between the contenders. Rank one must select
column three and the last valid key must occupy column 2050.
Compare a single compressed history update with chunked writes
for identical valid keys. Use the existing synthetic filler to
avoid a quadratic 2049-token prefill. Observe top-k inputs and
outputs, then check physical selection and backend masks against
an enumeration of valid columns. Include unavailable selections.

Reduce only the rotating query component by powers of two.
Check the gap against the sum of both score errors. Count a
winner as stable only when separated. Allow either tied key
once, require every leader and never sort tied scores into a
reference order.

The existing small decoder uses six static and eight rotary
coordinates. Keep its T994 bounds intact. Exercise a separate
small V2 and V3 dense decoder with 128 static and 64 rotary
channels, real dynamic caches and synthetic weights. Compare
both rows (adjacent and sparse positions) with an independent
full-prefix FP64 reconstruction at rounded phase inputs.
Measure the scaled score before masking, cached states,
probabilities and logits. Calibrate on seeds 771–773 and freeze
bounds before 774–776. Retain the scope of T914 unless new
public evidence changes an individual field.

## P752 — Verify padded V3.2 index selection

**Progress** — **1/1 engine tasks complete** (T1003). **P0**

- [x] **T1003** *(DONE)* T1002. Verify compact cache, scores, ranks, physical IDs and eager and SDPA mask conversion through repeated counts and chunk boundaries. Reject missing observations, padding leakage and rank substitution. — Both builds passed eight index cases and 164 YaRN tests. Rank one maps to column three. [T1003](calibration/verification.md#t1003-results).

## P753 — Separate ties from stable index cutoffs

**Progress** — **1/1 engine tasks complete** (T1004). **P0**

- [x] **T1004** *(DONE)* T1003. Compare a separated pair, a near tie and an exact tie at the 2048th slot. Verify the error budget, unique membership, tie alternatives, invalid selections and restoration. — Both builds passed 20 index cases. All four near ties remained uncertain. [T1004](calibration/verification.md#t1004-results).

## P754 — Replay full-width MLA decoder scores

**Progress** — **1/1 engine tasks complete** (T1005). **P0**

- [x] **T1005** *(DONE)* T1004. Observe native V2 and V3 scores for prefill, chunked continuation and single-token decode. Check the 192-channel scale, latent and rotary handoffs, full-prefix reference and isolated faults in FP32. — Both builds passed 150 measurements with peak FP32 score error below 3e-8. [T1005](calibration/verification.md#t1005-results).

## P755 — Calibrate full-width decoder precision

**Progress** — **1/1 engine tasks complete** (T1006). **P1**

- [x] **T1006** *(DONE)* T1005. Freeze separate low-precision limits, exercise both table paths and disjoint seeds, reject incomplete, nonfinite and excessive measurements and report observed maxima. — Both builds matched 7,200 measurements. The revised latent limit passed 48 fresh holdouts. [T1006](calibration/verification.md#t1006-results).

## P756 — Reconcile regressions and public evidence

**Progress** — **1/1 engine tasks complete** (T1007). **P1**

- [x] **T1007** *(DONE)* T1006. Match fresh passing test IDs to both collections, recheck numerical baselines and public evidence, and document remaining limitations and the next reproducible gap. — Both builds passed 6,988 Python and 93 Rust tests. T914, T919 and T957 matched. [T1007](calibration/verification.md#t1007-results).


## P757 — Check the combined MLA head width

At `fdd9283`, edit only `qk_head_dim` from 14 to 8 on the
resolved configuration or the second attention layer of the
small V2, V3 or V3.2 decoder. Both builds still return `mla`.
The live module uses that width for its query view. An edit
to the separate rotary `head_dim` already fails the grid check.

Before P756, require the combined width on the official
configuration and every original attention layer to equal
the integer sum used for the projection and graph. Reject
missing and numerically equal non-integers. Keep the existing
rotary and index dimensions separate. Repeat the native
matrix check and affected regressions after this fix.

**Progress** — **1/1 engine tasks complete** (T1008). **P0**

- [x] **T1008** *(DONE)* T1006. Detect inconsistent declared and per-layer Q/K widths in prefill and decode. Check missing evidence, type changes, restoration and unaffected neighboring models. — Both builds rejected the six previously accepted edits and passed 18 checks. [T1008](calibration/verification.md#t1008-results).


## P758–P762 design and acceptance

Follow the [T1007 priorities](calibration/verification.md#priorities-after-t1007).
At `08af420`, the existing YaRN export fixtures require four
frequency pairs and V2 has a direct query projection. T1005
uses 32 pairs and rank 20. The ten T1007 manual requests cannot
yet run through the regular export checks.

Keep the four-pair cases and their limits unchanged. Prepare
independent V2 and V3 meta decoders for the two-layer synthetic
fixture, check the requested widths and ranks before loading,
then check the actual phase table and inputs. Hand off the
eight-token eager cache to two consecutive exported SDPA steps.
Compare each boundary tensor and output with the rounded-phase
FP64 prefix. Compare FP64 products of the captured Q/K with both
that reference and the directly observed eager scores on the
same inputs. Fused internal arithmetic remains unobserved.

Use seeds 783–785 for calibration. Freeze per-field absolute
and relative L2 limits in input epsilon units using the T946
rule before running 786–788. Include BF16 and FP16, constructor
and cast grids, adjacent and sparse positions. Keep the T1006
eager checks separate. In V3.2 give two rows different counts
at a common capacity, with 2049 and 2048 valid keys. A broadcast
of either row's ranks, scores or mask must fail. Keep the real
index budget, synthetic weights and offline scope of T1003.
No public coverage increase follows from synthetic tests alone.

## P758 — Validate full-width export preparation

**Progress** — **1/1 engine tasks complete** (T1009). **P0**

- [x] **T1009** *(DONE)* T1007. Check independent width and low-rank settings, meta and materialized grids, changes, missing evidence and restoration in both builds. — Both builds passed ten new preparation checks and twelve existing grid controls. [T1009](calibration/verification.md#t1009-results).

## P759 — Compare exported and eager MLA scores

**Progress** — **1/1 engine tasks complete** (T1010). **P0**

- [x] **T1010** *(DONE)* T1009. Replay both FP32 decodes, verify phase inputs, SDPA ports, cache reads and outputs, and compare reconstructed scores to both references. Test missing calls and isolated corruptions. — Both builds passed 113 wide checks. The peak FP32 difference from eager scores was below 1.27e-8. [T1010](calibration/verification.md#t1010-results).

## P760 — Calibrate exported MLA measurements

**Progress** — **1/1 engine tasks complete** (T1011). **P1**

- [x] **T1011** *(DONE)* T1010. Freeze independent BF16 and FP16 export limits, check fresh holdouts and reject missing, nonfinite, mislabeled and out-of-bounds measurements. — Both builds passed 164 wide checks, including 24 fresh holdouts with unchanged limits. [T1011](calibration/verification.md#t1011-results).

## P761 — Verify batched V3.2 index selection

**Progress** — **1/1 engine tasks complete** (T1012). **P1**

- [x] **T1012** *(DONE)* T1011. Compare compact cache contents, scores, ranks, physical columns and masks to independent per-row expectations across chunk boundaries. Reject cross-row leakage and padding errors. — Both builds passed all 24 index cases, including four unequal-count batches. [T1012](calibration/verification.md#t1012-results).

## P762 — Reconcile verification results

**Progress** — **1/1 engine tasks complete** (T1013). **P1**

- [x] **T1013** *(DONE)* T1012. Reconcile fresh test IDs in both environments, check numerical and public baselines, record limitations and identify the next reproducible gap. — Both builds passed 7,065 Python and 93 Rust tests. T914, T919 and T957 matched. [T1013](calibration/verification.md#t1013-results).


## P763 — Require integer MLA dimensions and index settings

At `a13cea0` on both T946 builds, use `mla_model(family, 8)`
and `mla_graph(model, "decode")` from `tests/test_semantics.py`.
Set the second attention layer's `qk_rope_head_dim` to 8.0.
The verifier still returns `mla` on V2, V3 and V3.2. Repeat
on a tiny CPU eager decoder with four tokens. PyTorch rejects
the floating split size on all three. The other four layer
dimensions and the V3.2 indexer fields also accept numerically
equal floats in the verifier.

Before P762, reuse the type-sensitive comparison already used
for the combined width. Preserve the optional direct-query
rank. Reject missing attributes and changed types on each
original layer, including both selector layouts. Verify control
inputs, isolated edits and restoration in prefill and decode.
Repeat the affected regressions and public matrix afterwards.

**Progress** — **1/1 engine tasks complete** (T1014). **P0**

- [x] **T1014** *(DONE)* T1012. Close the observed MLA and V3.2 type checks, preserving both projection paths, neighboring decoders and the public schema. — Both builds now reject 21 previously accepted edits. All 28 targeted checks passed. [T1014](calibration/verification.md#t1014-results).


## P764–P768 design and acceptance

Follow the [T1013 priorities](calibration/verification.md#priorities-after-t1013).
At `1fc0f36` both T946 builds reproduce the V3.2 missing
`q_proj` in the independent prefix. With seed 789, reducing
the budget from 2048 to three changes final logits by up to
0.322421, yet both native runs share one implementation.

Use the pinned V3.2 YaRN settings, two synthetic dense layers,
FP32 CPU, real index width and head count. Recompute index
projections, normalization and scores in FP64 from the weights
at rounded phase inputs. Enumerate valid causal columns per row.
Require separation at the selection boundary before using the
independent mask. Compare finite scores and masked slots separately.
Use the existing MLA reference with interleaved rotation, the
indexer's split-half rotation and the existing numerical tolerances.
Exclude padded queries from numerical output comparisons. Check
all compact slots, including unused capacity. Exercise seeds 789
and 790 with different padding in each row.

Replay 3+2+3+1+1 natively and the last two single-token steps
through the actual export wrapper. Preserve six states including
each layer's compact history. Short requests use three slots for
eviction and 2048 as a control. Then exercise an actual eviction
at the released budget with a bounded-memory CPU prefix, without
copying a key to fill the history. If a cutoff is ambiguous, fail
closed and record the limitation. Keep both builds offline and
keep synthetic results separate from public coverage.

## P764 — Reconstruct V3.2 selection independently

**Progress** — **1/1 engine tasks complete** (T1015). **P0**

- [x] **T1015** *(DONE)* T1013. Verify FP64 compact keys, pre-selection scores, cutoff gaps and physical IDs against both selector layouts. Reject ties, missing observations, altered scores and misplaced columns. — Eight targeted checks passed per build. Both seeds agreed on physical columns. [T1015](calibration/verification.md#t1015-results).

## P765 — Check both sparse decoder layers

**Progress** — **1/1 engine tasks complete** (T1016). **P0**

- [x] **T1016** *(DONE)* T1015. Use independent selection in the full prefix. Compare eager probabilities, six states and logits across chunk boundaries and both budgets. Check isolated changes and recovery. — Both builds matched all 20 prefix steps. The maximum logit error was below 2.41e-7. [T1016](calibration/verification.md#t1016-results).

## P766 — Carry sparse states across exported steps

**Progress** — **1/1 engine tasks complete** (T1017). **P0**

- [x] **T1017** *(DONE)* T1016. Verify the prepared V3.2 decoder, two consecutive exported SDPA masks, reads, outputs and state handoffs. Reject missing or corrupt states and masks. — Both builds passed 23 checks, including eight consecutive-step exports per build. [T1017](calibration/verification.md#t1017-results).

## P767 — Exercise the released selection budget

**Progress** — **1/1 engine tasks complete** (T1018). **P1**

- [x] **T1018** *(DONE)* T1017. Compare a two-layer synthetic decoder at 2048 and 2049 valid tokens with the independent prefix. Require a separated cutoff and one physical exclusion in each layer at 2049. — Both builds matched the two exact 2049-token exclusions and rejected a layer swap. [T1018](calibration/verification.md#t1018-results).

## P768 — Reconcile sparse verification

**Progress** — **1/1 engine tasks complete** (T1019). **P1**

- [x] **T1019** *(DONE)* T1018. Reconcile fresh offline regressions, review public and numerical baselines, document measured limits and prioritize the next reproducible gap. — Both builds passed 7,082 Python and 93 Rust tests. T914, T919 and T957 matched. [T1019](calibration/verification.md#t1019-results).


## P769 — Honor the explicit V3.2 MLP schedule

On both builds at `5871c0e`, set `mlp_layer_types` to
`["dense", "sparse"]` and `first_k_dense_replace` to two in
the three-slot fixture. Transformers constructs a second-layer
MoE. The FP64 prefix asks that block for a missing `down_proj`.
The reverse override fails on a missing `gate`. The observer
also counts one MoE group ranking as a third index selection.

Before P768, follow the V3.2 layer list and preserve the V3
prefix rule. Scope index observations to the actual indexers.
Compare the second-layer router, dispatch, routed and shared
branches to the existing independent MoE arithmetic, along
with the two physical masks, states and logits. Exercise both
overrides and an agreeing schedule with synthetic parameters.
Reject missing or invalid schedules and changed assignments.

**Progress** — **1/1 engine tasks complete** (T1020). **P0**

- [x] **T1020** *(DONE)* T1018. Verify explicit V3.2 dense and sparse schedules in eager replay, separating expert routing from key selection. Repeat the affected regressions before T1019. — All 32 checks passed on both builds, including both conflicting schedules. [T1020](calibration/verification.md#t1020-results).


## P770–P774 design and acceptance

Follow the [T1019 priorities](calibration/verification.md#priorities-after-t1019).
At `68ed393`, the two offline builds reproduce seed 794 BF16
constructor column 5 replacing column 7 at layer 0, row 1,
query 8. The native top-k inputs are FP32 even though the six
states are BF16. Existing FP32 score limits cannot distinguish
a changed ranking from a wrong physical index. The current MoE
export observer also counts every top-k as an expert ranking.

Use the T1016 synthetic two-row fixture, three-key budget,
rounded phase inputs, FP64 arithmetic from the original weights
and both T946 builds offline. Keep FP32 criteria, production
interfaces and public field counts independent of this work.

## P770 — Diagnose physical selection at low precision

**Progress** — **1/1 engine tasks complete** (T1021). **P0**

- [x] **T1021** *(DONE)* T1019. For seeds 789–800 compare full and chunked native selection, physical IDs, masked ranks and all heads. Separate ties, overlapping score intervals and set changes. Check seed 794 with a conditional first-layer replay excluded from verification. Reject missing, duplicate and misplaced IDs. — 49 checks passed per build. Nine of 1,440 decisions changed and 11 more had overlapping intervals. [T1021](calibration/verification.md#t1021-results).

## P771 — Calibrate sparse native and exported measurements

**Progress** — **1/1 engine tasks complete** (T1022). **P0**

- [x] **T1022** *(DONE)* T1021. Measure both BF16 and FP16 grid paths on seeds 801–803. Compare five native chunks and two exported steps to independent prefixes. Require exact state history, support and unused slots. Report changed sets separately. Freeze per-path absolute and relative L2 limits by T946 before holdouts. — Ten of 12 requests contributed 970 measurements per build. Both BF16 runs of seed 803 changed selection. [T1022](calibration/verification.md#t1022-results).

## P772 — Validate frozen limits on fresh requests

**Progress** — **1/1 engine tasks complete** (T1023). **P0**

- [x] **T1023** *(DONE)* T1022. Replay seeds 804–806 without retuning. Report the full denominator and changed or ambiguous selections, check missing and corrupt measurements, retain the adjacent FP32 controls. — All 679 matching measurements passed on seven requests per build. Five BF16 requests changed sets. [T1023](calibration/verification.md#t1023-results).

## P773 — Verify exported routing with indexed attention

**Progress** — **1/1 engine tasks complete** (T1024). **P1**

- [x] **T1024** *(DONE)* T1023. Replay the T1020 FP32 routed second layer across two actual exports. Distinguish both index selections from all three router rankings. Check independent masks, assignments, batched expert arithmetic, reductions, logits and all six states. Reject isolated selection and handoff faults. — Both exports matched the independent masks, routing and six states on each build. Peak logit error stayed below 1.66e-7. [T1024](calibration/verification.md#t1024-results).

## P774 — Reconcile verification evidence

**Progress** — **1/1 engine tasks complete** (T1025). **P1**

- [x] **T1025** *(DONE)* T1024. Reconcile both offline test collections and numerical and public baselines. Record the measured scope, unresolved limits and next reproducible gap. — Both builds passed 7,158 Python and 93 Rust tests. The three baselines matched. Five exploratory requests changed expert assignments. [T1025](calibration/verification.md#t1025-results).


## P775–P779 design and acceptance

Follow the [T1025 priorities](calibration/verification.md#priorities-after-t1025).
On both T946 builds at `c327d53`, seed 795 reproduces an
`export.9.group_inputs_1` conflict on both low-precision constructors,
even where BF16 exported and FP64 expert IDs agree. The observer
rounds a preserved FP32 correction bias. The full-model cast really
does round this buffer. Check actual gate weight, bias and grid
separately. Use the two-layer synthetic V3.2 decoder offline.

Check physical key support and live dispatch before comparing with
the original parameters in FP64. An invalid rank is an error even
on a request whose selections changed. Keep ambiguous and changed
requests out of joint calibration, including changes before export.
Preserve FP32 checks, T1022 limits and public field accounting.

## P775 — Locate native routing changes

**Progress** — **1/1 engine tasks complete** (T1026). **P0**

- [x] **T1026** *(DONE)* T1025. Replay seeds 789–800 in full and five chunks for both low dtypes and grid paths. Verify actual group and expert rankings, normalized weights and dispatch. Locate changes against FP64 per valid query. Reject missing or inconsistent observations. — Both builds passed 49 cases. The same five expert and two group changes recurred in full and chunked calls. [T1026](calibration/verification.md#t1026-results).

## P776 — Check exported low-precision dispatch

**Progress** — **1/1 engine tasks complete** (T1027). **P0**

- [x] **T1027** *(DONE)* T1026. Fix the correction bias check and validate two exported decode steps with six carried states. Include all five changed native requests and stable controls. Detect isolated rank, precision, dispatch and handoff faults even after a changed decision. — Ten of 16 requests matched throughout. Seed 797 exposed an export-only reversal. Both builds passed 19 joint export and 226 adjacent routing tests. [T1027](calibration/verification.md#t1027-results).

## P777 — Calibrate and challenge the joint path

**Progress** — **1/1 engine tasks complete** (T1028). **P1**

- [x] **T1028** *(DONE)* T1027. Freeze separate joint limits by T946 on seeds 807–809 before running 810–812. Require matching keys, groups and experts across the request. Report excluded requests and missing or excessive measurements. Keep dense limits unchanged. — Eight requests per split qualified on both builds. All 1,072 held-out measurements passed without retuning. [T1028](calibration/verification.md#t1028-results).

## P778 — Verify the two released-budget exports

**Progress** — **1/1 engine tasks complete** (T1029). **P1**

- [x] **T1029** *(DONE)* T1028. Carry 2047 native tokens into exported tokens 2048 and 2049 on seed 789. Check BF16 and FP16 on both grid paths against native and FP64, including compact ranks, layer-specific exclusions, overlap and negative controls. Report observations separately from three-key limits. — All 32 decisions per build agreed, including both exclusions. The 256 measurements remain separate from short-path bounds. [T1029](calibration/verification.md#t1029-results).

## P779 — Reconcile evidence and next priorities

**Progress** — **1/1 engine tasks complete** (T1030). **P1**

- [x] **T1030** *(DONE)* T1029. Reconcile both offline collections, numerical baselines and public matrix. Record the remaining limitations and prioritize a measured gap. — Both builds passed 7,256 Python and 93 Rust tests. Three baselines matched. Two synthetic requests were excluded by padded cutoffs. [T1030](calibration/verification.md#t1030-results).


## P780 — Scope router cutoffs to valid queries

At `f580962`, [T1030](calibration/verification.md#t1030-results)
identified two synthetic requests rejected for padded router
gaps. Apply the query mask to ambiguity only, for the live
rankings and the independent FP64 reference. Keep dispatch,
score order, ID range and uniqueness checks on all slots.
Compare with the same mask when the current chunk is shorter
than the prefix. Leave the public protocol and limits unchanged.

**Progress** — **1/1 engine tasks complete** (T1031). **P0**

- [x] **T1031** *(DONE)* T1030. Recover the masked cases at seeds 954 and 985. Reject the valid near tie at seed 866, malformed IDs on padding and mismatched masks. Recheck the paired sample and affected paths in both environments. — Both masked cases recovered. One valid ambiguity remains in 480 paired requests. Passed IDs cover all 7,260 cases per build. [T1031](calibration/verification.md#t1031-results).


## P781–P785 design and acceptance

Follow the [T1031 priorities](calibration/verification.md#priorities-after-t1031).
At `7f97afc` both offline builds reproduce the 58 FP32 gates of
the pinned V3.2 constructor. Graph preparation casts their weights
to BF16 and preserves FP32 correction and rotary buffers. Loading
a synthetic state with `assign=True` can replace those dtypes.
Check the actual named parameters and buffers on each side of
that assignment. Keep the original FP64 reference, constructor,
whole-model cast and prepared parameter cast distinct.

Use the two-layer synthetic CPU fixture. Check live winners and
six carried states even when an earlier decision changed. Exclude
requests with ambiguous or changed valid selections from joint
calibration. Freeze separate bounds before opening the holdout.
Keep the 2048-key boundary observational. Leave production casting,
public fields and checkpoint byte accounting unchanged.

## P781 — Verify prepared gate precision

**Progress** — **1/1 engine tasks complete** (T1032). **P0**

- [x] **T1032** *(DONE)* T1031. Check all 58 gates, folded representatives and three precision policies against the pinned meta model. Verify the synthetic state before and after assignment. Reject missing, retyped or mis-shaped gate and buffer evidence. — Both builds verified 58 pinned gates, one folded gate and six synthetic precision combinations. Four isolated state faults were detected. [T1032](calibration/verification.md#t1032-results).

## P782 — Isolate changed assignments

**Progress** — **1/1 engine tasks complete** (T1033). **P0**

- [x] **T1033** *(DONE)* T1032. Replay the eight T1031 changes, valid ambiguity 866 and stable controls in full, chunks and two exports. Distinguish policy differences from FP64 disagreements on keys, groups and experts. Reject state and dispatch faults. — Of 33 requests, 17 matched FP64, 15 changed and one had an ambiguous valid cutoff. Both builds rejected missing evidence after a change. [T1033](calibration/verification.md#t1033-results).

## P783 — Calibrate the parameter cast

**Progress** — **1/1 engine tasks complete** (T1034). **P1**

- [x] **T1034** *(DONE)* T1033. Use T946 on seeds 1029–1032 for the parameter-only three-key path. Freeze both build maxima by dtype, path and role before testing 1033–1036. Record exclusions, missing evidence and bound failures independently of T1028. — Seven of eight requests matched in each split. All 938 holdout measurements passed per build. The original T1028 guard still rejects FP16 seed 1031. [T1034](calibration/verification.md#t1034-results).

## P784 — Check routed eviction and handoff

**Progress** — **1/1 engine tasks complete** (T1035). **P1**

- [x] **T1035** *(DONE)* T1034. Match the T1029 dense control with a routed second layer. Exercise actual native and exported tokens 2048 and 2049 from the same native prefix. Check physical ranks, group and expert assignments, dispatch, six states and isolated faults. Report coverage separately from short paths. — All 48 key sets and 24 router decisions matched at tokens 2048 and 2049 per build. A modified prefix index key now fails at token 128. [T1035](calibration/verification.md#t1035-results).

## P785 — Reconcile and prioritize

**Progress** — **1/1 engine tasks complete** (T1036). **P1**

- [x] **T1036** *(DONE)* T1035. Reconcile both offline collections and public and numerical baselines. Document the measured scope, unresolved gaps and next reproducible priorities. — Both builds passed 7,323 Python and 93 Rust tests. All three baselines matched. The warm-up exposed an ambiguous FP16 decision at query 819. [T1036](calibration/verification.md#t1036-results).


## P786 — Verify warm-up routing

At `71cfce3`, [T1036](calibration/verification.md#t1036-results)
showed that boundary agreement coexists with earlier differences.
Use the same paired weights and token sequence. Observe live ranks
and dispatch per chunk. Compare the joined groups and experts to
the unsliced FP64 reference. Identify the first ambiguous position
without changing the cutoff or admitting an incomplete request.
Keep this check separate from the two token boundary result.

**Progress** — **1/1 engine tasks complete** (T1037). **P0**

- [x] **T1037** *(DONE)* T1036. Lock all 2,047 valid positions across 32 chunks for five settings and the FP16 constructor exclusion at query 819. Check exact change locations and reject missing evidence. — Five complete prefixes yielded 47 expert and 10 group differences across 10,235 positions. Query 819 remained excluded. Both suites covered 7,329 unique tests. [T1037](calibration/verification.md#t1037-results).


## P787–P791 design and acceptance

Follow the [T1037 priorities](calibration/verification.md#priorities-after-t1037).
At `94426bd` the last MoE runs after both caches have been
written. Swap the two existing MLPs and their schedule in both
the CPU model and independent reference. Retain identical weights,
input, mask and FP32 buffers across the constructor and parameter
cast. A BF16 screen over seeds 789–1028 found nine seeds with a
different early expert set. Start with row 1, query 8 of seed 819
and the adjacent valid tokens. Keep exact live rankings separate
from FP64 disagreement. Measure a single intervention separately
from normal replay. No change to production casting or public fields.

For the original final MoE, vary both initialization and input seed
together across 790 and 791, retaining 789 as a control. Check
both low precisions and all three policies. Account separately for
the 2,047-token warm-up, native boundary and exported boundary.
Keep ambiguous decisions, changed assignments and missing observations
out of any matched set. Do not transfer three-key precision limits.

## P787 — Check early routing

**Progress** — **1/1 engine tasks complete** (T1038). **P0**

- [x] **T1038** *(DONE)* T1037. Check live layer-zero gate inputs, decisions and dispatch in full and chunked requests against the independent reference. Include changed and stable controls, reject a missing or corrupted observation and retain final-layer diagnostics. — Both builds passed 72 adjacent cases. Ten settings matched, two differed and four were excluded by the independent index cutoff. [T1038](calibration/verification.md#t1038-results).

## P788 — Trace the effect of one decision

**Progress** — **1/1 engine tasks complete** (T1039). **P0**

- [x] **T1039** *(DONE)* T1038. Isolate an early assignment change. Verify its residual, compact key slot, latent and rotary states and later logits with matched neighbors and a causal control. Reject broken state evidence. — Both builds rejected a damaged fresh write and read. A single intervention changed four valid logit positions for 854 and one for 1020. [T1039](calibration/verification.md#t1039-results).

## P789 — Expand prefix coverage

**Progress** — **1/1 engine tasks complete** (T1040). **P1**

- [x] **T1040** *(DONE)* T1039. Replay independent seeds through 32 native chunks. Check causal support, router decisions and all six carried states. Record strict eligibility and exact disagreements with the unsliced reference. Challenge missing or invalid observations. — 17 of 18 prefixes completed, with 44 group and 139 expert differences across 34,799 positions. No complete prefix matched throughout. [T1040](calibration/verification.md#t1040-results).

## P790 — Sample eviction and handoff

**Progress** — **1/1 engine tasks complete** (T1041). **P1**

- [x] **T1041** *(DONE)* T1040. Verify native and exported tokens 2048 and 2049 on the same new prefixes. Check physical key choices, experts, groups and state handoff independently of warm-up agreement. Preserve exclusions and report denominators. — Across three seeds all 144 boundary key sets and 72 router decisions matched per build. All six inputs and outputs were challenged. [T1041](calibration/verification.md#t1041-results).

## P791 — Reconcile the evidence

**Progress** — **1/1 engine tasks complete** (T1042). **P1**

- [x] **T1042** *(DONE)* T1041. Reconcile both offline suites, public fields and numerical baselines. Document the observed scope, any unresolved decisions and the next reproducible priorities. — Both builds passed 7,374 Python and 93 Rust tests. All three baselines matched. The early export and separate gate input and weight probes define the next priorities. [T1042](calibration/verification.md#t1042-results).


## P792–P796 design and acceptance

Follow the [T1042 priorities](calibration/verification.md#priorities-after-t1042).
Both builds currently request a missing dense down projection on
layer zero for early seeds 854 and 1020. Prepare the explicit
sparse then dense schedule on the same synthetic weights. Keep
the strict meta and assigned inventories. Observe the routed
block between the first attention and its residual. Check both
physical key selections independently. Compare two exported
steps with the native and FP64 controls. Challenge the changed
token and a later read, including a non-reader. Preserve every
ambiguous cutoff and keep the final-layer limits separate.

For the final MoE use the existing 32 chunks for parameter-cast
seeds 790 and 791 in both low precisions. Compare original and
observed gate inputs crossed with original and rounded weights
in FP64. Hold the correction fixed. Reproduce the live group and
expert sets, isolate query 698 in the weight-only control and
account for overlapping, cancelled and joint-only differences.
These are diagnostics on synthetic V3.2 inputs. No new bounds,
production casts, public evidence grades or protocol changes.

## P792 — Prepare early exports

**Progress** — **1/1 engine tasks complete** (T1043). **P0**

- [x] **T1043** *(DONE)* T1042. Prepare the early schedule with exact state names, dtypes and shapes. Reject mismatched schedules, missing evidence and precision changes. Keep both final-layer budgets working. — Seven cases passed per build. Both schedules rejected all five injected faults. [T1043](calibration/verification.md#t1043-results).

## P793 — Inspect early dispatch

**Progress** — **1/1 engine tasks complete** (T1044). **P0**

- [x] **T1044** *(DONE)* T1043. Separate layer-zero dispatch from the second index selection and attention. Verify projection, rankings, both batched products, reduction, shared branch and residual. Inject missing, repeated and incorrect observations. — Five cases passed per build. All 25 early observation faults failed at the expected checks. [T1044](calibration/verification.md#t1044-results).

## P794 — Follow early routing through decode

**Progress** — **1/1 engine tasks complete** (T1045). **P0**

- [x] **T1045** *(DONE)* T1044. Compare two exported steps with native and FP64 decisions, including stable, changed and excluded cases. Isolate the effect of one cached change on a reader and a non-reader. Verify the six carried states. — 42 cases passed per build. Ten settings matched, two changed and four stayed excluded. Six causal suffix comparisons agreed with native reads. [T1045](calibration/verification.md#t1045-results).

## P795 — Separate gate input and weight effects

**Progress** — **1/1 engine tasks complete** (T1046). **P1**

- [x] **T1046** *(DONE)* T1045. Check all four substitutions against the long-prefix controls at group and expert granularity. Lock disagreement positions and counts, including overlap, cancellation, joint-only differences and the ambiguous query. Reject damaged observations. — 19 cases passed per build. Joint substitutions matched live sets at all 8,188 positions. Weight-only attribution excluded queries 698 and 1443. [T1046](calibration/verification.md#t1046-results).

## P796 — Reconcile the evidence

**Progress** — **1/1 engine tasks complete** (T1047). **P1**

- [x] **T1047** *(DONE)* T1046. Reconcile both offline suites with the saved numerical and public-field evidence. Document scope, exclusions and next priorities with reproducible checks. — Both builds passed 7,377 Python and 93 Rust cases. Archived results matched. Short masked exports and early 2048-key evictions need separate checks. [T1047](calibration/verification.md#t1047-results).


## P797 — Handle masked and underfilled index selections

**Progress** — **1/1 engine tasks complete** (T1048). **P0**

The [T1047 five-token probe](calibration/verification.md#priorities-after-t1047)
found a false rejection while checking the changed token itself.
In both local V3.2 implementations, `select_topk_indices` takes
the smaller of the score width and the key budget and masks
negative-infinity picks to -1. `select_indexer_tokens` pads the
rest of the budget to -1. For one-token decode reconstruct the
physical selection from the row mask and observed ranks. Require
valid score support and a complete set of unique in-range raw ranks,
even for a masked query. Keep full-budget faults detectable.

- [x] **T1048** *(DONE)* T1047. Replay both early BF16 seeds from a one-token prefix through length six. Check masked and underfilled rows, physical keys, live dispatch, six carried states and the first eviction. Reject damaged records and reconcile both offline suites. — Both builds passed 7,380 Python tests. Two five-step exports passed, with the eager and SDPA difference recorded separately. [T1048](calibration/verification.md#t1048-results).


## P798–P802 design and acceptance

The [T1048 probe](calibration/verification.md#priorities-after-t1048)
found a BF16 expert change at row zero, query four. Before
isolating the context, compare the actual inputs to both
attention implementations on the same synthetic V3.2 model.
Use the independent FP64 support, a fresh cache, seed 789 as a
control and seed 854 as the changed case. Require complete,
aligned observations. Substitute only one context and compare
the projection, residual and routing with both untouched runs.

The [T1047 probe](calibration/verification.md#longer-early-routing-probe)
also found prefix differences and three exclusions with 2048
keys. Reuse the same parameter-cast weights, moving the sparse
MLP to layer zero in both copies. Compare all 32 prefix chunks
to the full reference. Only run the eligible pairs through
native and exported lengths 2048 and 2049. Check both physical
selections, dispatch and all six states. Keep cutoff failures
and prefix drift separate from local agreement. No new precision
limits, production changes or public evidence upgrades.

## P798 — Compare attention inputs

**Progress** — **1/1 engine tasks complete** (T1049). **P0**

- [x] **T1049** *(DONE)* T1048. Check Q, K, V, scale, physical columns and mask at layer zero. Compare both backends with the reference support. Reject missing, shifted and malformed observations. — Four cases passed per build. Both seeds matched inputs and independent support. All 14 faults per seed were rejected. [T1049](calibration/verification.md#t1049-results).

## P799 — Isolate the attention context

**Progress** — **1/1 engine tasks complete** (T1050). **P0**

- [x] **T1050** *(DONE)* T1049. Follow the context difference through projection, residual, gate and dispatch. Swap the affected context both ways and preserve all neighboring tokens. Check the stable seed and chunk controls. — Six cases passed per build. Four substitutions reproduced the donor path at one token and preserved every neighbor. [T1050](calibration/verification.md#t1050-results).

## P800 — Verify long early routing

**Progress** — **1/1 engine tasks complete** (T1051). **P0**

- [x] **T1051** *(DONE)* T1050. Compare every prefix assignment for seeds 789–791 in BF16 and FP16. Identify live and reference ambiguities separately, pin the changed positions and test the comparison with damaged observations. — Both builds passed 25 cases. The comparable prefixes had 25 expert changes at 6,141 positions. Three ambiguous settings remain excluded. [T1051](calibration/verification.md#t1051-results).

## P801 — Replay long early exports

**Progress** — **1/1 engine tasks complete** (T1052). **P0**

- [x] **T1052** *(DONE)* T1051. Verify both native and exported boundary steps on eligible prefixes. Check the schedule, cache handoff, evictions, route and injected faults without reusing three-key tolerances. — Both builds passed 22 cases. The three new settings matched all 24 key sets and 12 routing decisions. One BF16 overlap persisted on both paths. [T1052](calibration/verification.md#t1052-results).

## P802 — Reconcile numerical evidence

**Progress** — **1/1 engine tasks complete** (T1053). **P1**

- [x] **T1053** *(DONE)* T1052. Run both offline suites, replay archived evidence, reconcile model coverage and document remaining gaps with reproducible next checks. — Both environments passed 7,393 Python and 93 Rust tests. Archived evidence matched. Two single-token probes distinguish retained and evicted columns. [T1053](calibration/verification.md#t1053-results).


## P803–P807 design and acceptance

The [two T1053 probes](calibration/verification.md#priorities-after-t1053)
leave a routing question and a score attribution question. Both
use synthetic DeepSeek V3.2 on CPU with the 2048-key budget.
Keep the checks in the existing numerical tests. Do not change
the cutoff rules, public evidence, protocol or production model.

For seed 791 BF16, save an untouched prefix. In fresh runs force
only query 1437 or 1040 to use its independent FP64 expert set.
Reweight from the live logits. Check dispatch, every neighbor
and the exact position of each state change. Decode lengths
2048 and 2049 natively and by export, retaining each run's own
six states. Compare each with its matching control, including
the case where a stored position is no longer read.

For seed 789 BF16, capture layer one's normalized FP64 input
before and after moving the MoE. Under identical rounded phases,
vary the query and current key independently. Check the full
score vector, physical columns and mixed past-key controls in
both directions. Separate the per-head weights from the query
projection and corroborate with independent score arithmetic.
Reject single faults even if the eviction is unchanged. Report
forced decisions separately from observed ones on both builds.

## P803 — Validate one forced prefix assignment

**Progress** — **1/1 engine tasks complete** (T1054). **P0**

- [x] **T1054** *(DONE)* T1053. Check unchanged logits, normalized dispatch and all six prefix tensors. Reject shifted, missing and extra changes. — Four cases passed per build. Both substitutions preserved all other assignments and changed exactly three state slots each. [T1054](calibration/verification.md#t1054-results).

## P804 — Trace the first eviction after a forced assignment

**Progress** — **1/1 engine tasks complete** (T1055). **P0**

- [x] **T1055** *(DONE)* T1054. Replay the two prefixes with untouched controls on native and exported paths. Check actual reads, logits, carried state and damaged support. — Both builds reproduced the four paired logit comparisons. The effect disappeared only when column 1437 was omitted. [T1055](calibration/verification.md#t1055-results).

## P805 — Isolate the current query and key

**Progress** — **1/1 engine tasks complete** (T1056). **P0**

- [x] **T1056** *(DONE)* T1055. Separate the last query from its key in both directions and verify the past-key controls and all physical scores. — Both builds passed 32 selector comparisons. The current key changed only its own score. The query side changed all 2,049 scores. [T1056](calibration/verification.md#t1056-results).

## P806 — Verify the head contributions

**Progress** — **1/1 engine tasks complete** (T1057). **P0**

- [x] **T1057** *(DONE)* T1056. Split the query projection from the head weights. Cross-check score arithmetic, cutoffs and selected columns with targeted negative controls. — Both builds checked 16,392 FP64 scores. The largest difference was below 1.562e-17. Five fault controls failed as intended. [T1057](calibration/verification.md#t1057-results).

## P807 — Reconcile offline evidence

**Progress** — **1/1 engine tasks complete** (T1058). **P1**

- [x] **T1058** *(DONE)* T1057. Run both suites and archive comparisons. Recount public fields, distinguish synthetic findings and record reproducible next checks. — Both builds passed 7,397 Python and 93 Rust tests. The archived results matched. Native substitutions exposed a past-key interaction in both dtypes. [T1058](calibration/verification.md#t1058-results).


## P808–P812 design and acceptance

The [T1058 probes](calibration/verification.md#priorities-after-t1058)
show that the second V3.2 indexer can change all 2,049 scores
without changing the excluded column. The FP64 tests do not
observe the actual rounded operands. Extend the existing CPU
routing checks at seed 789 with the 2,048-key budget, casting
parameters to BF16 or FP16. Observe both the locked matmul and
the source einsum. Independently check 64 heads of width 128
and the FP32 reduction. Require negative controls for missing
observations, a non-boundary fault and incorrect cache reads.

Keep the two MLP orders and unmodified controls separate. Compare
each intervention against its own path. On the early receiver
replace the final-order query alone or with the head weights,
then replace one stored key. Expect 1423 alone to move the first
cutoff to 1586. With both projections, 1586 also suffices.
Use 1963 as a negative control. Check that only the intended
slot and score change, including cases with identical support.
Preserve the BF16 overlap, thresholds, public evidence grades,
protocol and production code. Reassess if untouched runs or
archive comparisons disagree.

## P808 — Validate live per-head arithmetic

**Progress** — **1/1 engine tasks complete** (T1059). **P0**

- [x] **T1059** *(DONE)* T1058. Capture both score operators. Recompute the per-head terms and weighted sum from rounded operands. Reject damaged or missing evidence away from the cutoff. — Both builds checked 131,136 head terms per request and rejected five faults in each dtype. [T1059](calibration/verification.md#t1059-results).

## P809 — Separate live projection inputs

**Progress** — **1/1 engine tasks complete** (T1060). **P0**

- [x] **T1060** *(DONE)* T1059. Swap the query, head weights and current key in both directions. Verify the receiver, score deltas, selected columns and actual reads. — Both builds passed 32 substitutions and four controls. The current key affected only its own score. [T1060](calibration/verification.md#t1060-results).

## P810 — Isolate a stored index key

**Progress** — **1/1 engine tasks complete** (T1061). **P0**

- [x] **T1061** *(DONE)* T1060. Edit one of three early-MoE prefix slots per run. Check the six states, one changed score and the resulting native attention support. — Both builds matched the expected evictions for 12 edits. Each altered only one score and one stored key. [T1061](calibration/verification.md#t1061-results).

## P811 — Replay the same intervention through export

**Progress** — **1/1 engine tasks complete** (T1062). **P0**

- [x] **T1062** *(DONE)* T1061. Use the actual exported projection operators and past_indexer_1 port. Check untouched and forced executions, retained state, selection and SDPA support. — Both builds reproduced all 12 exported edits. Six changed the selected set and logits. Six preserved both. [T1062](calibration/verification.md#t1062-results).

## P812 — Reconcile offline evidence

**Progress** — **1/1 engine tasks complete** (T1063). **P1**

- [x] **T1063** *(DONE)* T1062. Run both suites and archive comparisons. Recount release fields, document the limits of synthetic findings and prioritize reproducible gaps. — Both builds passed 7,405 Python and 93 Rust tests. Archives matched. The two attention outputs isolated the observed logit differences. [T1063](calibration/verification.md#t1063-results).


## P813–P817 design and acceptance

In the [T1063 experiment](calibration/verification.md#priorities-after-t1063)
both decoders produced token 66 while 58 BF16 or 57 FP16 logits
differed. Test the early-MoE, parameter-only seed 789 fixture from
the same 2,048-token native history. Observe each real eager matmul
and exported SDPA, verify the physical mask (omit 1712 then 1963),
YaRN scale, projected query, expanded cache and output projection
input. Capture the original context before any substitution.

Replay the three substitutions in each direction. The first alone
should align FP16 layer-two cache writes and all index scores.
Both should align all logits. Require the original routing checks
and reject missing, shifted or single-element faults. Independently
compute masked FP64 attention from each call's rounded operands.
Separate rounding in eager scores, softmax, probability storage
and accumulation. Compare per-head errors with matched operands
and keep opaque SDPA intermediates unknown. Treat substitutions
as diagnostics. Preserve the BF16 overlap, full-prefix limits,
public release grades and protocol. Reassess if either framework
changes the observed operators or control outcomes.

## P813 — Check live attention inputs and outputs

**Progress** — **1/1 engine tasks complete** (T1064). **P0**

- [x] **T1064** *(DONE)* T1063. Check the actual Q/K/V, scale, physical mask and projected context at both layers. Reject missing reads, wrong layers and isolated changes. — Both builds checked eight layer calls, including the masked keys and every projection input. [T1064](calibration/verification.md#t1064-results).

## P814 — Isolate context propagation

**Progress** — **1/1 engine tasks complete** (T1065). **P0**

- [x] **T1065** *(DONE)* T1064. Swap each context separately and both together in each direction. Check dispatch, projection inputs, all six states, scores, support and logits. — Both builds reproduced twelve swaps. The first context aligned FP16 state and scores. Both aligned every logit. [T1065](calibration/verification.md#t1065-results).

## P815 — Attribute eager rounding

**Progress** — **1/1 engine tasks complete** (T1066). **P0**

- [x] **T1066** *(DONE)* T1065. Recompute attention from rounded inputs in FP64 and check eager intermediates through the probability-weighted sum with independent fault controls. — Both builds reconciled all four signed effects and rejected missing, changed and masked operands. [T1066](calibration/verification.md#t1066-results).

## P816 — Compare per-head errors

**Progress** — **1/1 engine tasks complete** (T1067). **P0**

- [x] **T1067** *(DONE)* T1066. Quantify local eager and exported errors. Pair equal inputs, isolate FP16 input changes and report the limits of the comparison. — Both builds checked 12 untouched and eight forced head pairs. Two SDPA differences were adjacent FP16 values. [T1067](calibration/verification.md#t1067-results).

## P817 — Reconcile offline evidence

**Progress** — **1/1 engine tasks complete** (T1068). **P1**

- [x] **T1068** *(DONE)* T1067. Reconcile both test collections, numerical archives and public field counts. Document remaining uncertainties and prioritize reproducible next checks. — Each build passed 7,413 Python and 93 Rust tests. Archives matched. A seed 791 diagnostic isolated 17 remaining logit differences at routed channel 46. [T1068](calibration/verification.md#t1068-results).


## P818–P822 design and acceptance

The [T1068 experiment](calibration/verification.md#priorities-after-t1068)
left 17 of 128 FP16 logits unequal after copying both eager
contexts to export. On this synthetic DeepSeek V3.2 CPU decoder,
keep the first MoE, parameter-only cast and native 2,048-token
prefix. Vary model and token seeds independently and check both
attention reads at the first eviction. Keep seed 789 as a control.

For seed 791, bind a single addition to its actual routed and
shared inputs. Intervene on one channel per replay and compare
the rounded sum, next query, cache, scores and logits. Trace
the selected experts by ID through each path's actual operations.
Compute independent FP64 references from rounded operands and
locate the earliest observable difference. Distinguish product
rounding, reduction and final storage. Reject incomplete, shifted
and corrupted evidence even if the greedy token stays fixed.
Retain the ambiguous warm-up cutoff at query 1113. No change
to production arithmetic, public grades or protocol. Recheck
the conclusions if operators, ordering or cast behavior change.

## P818 — Independent prefix and decode seeds

**Progress** — **1/1 engine tasks complete** (T1069). **P0**

- [x] **T1069** *(DONE)* T1068. Check both attention layers, cache, masks and routing at seed 791 in both casts. Exercise a token-only change and confirm the residual logit differences. — Both builds passed four cases. Only FP16 with both seeds at 791 retained 17 of 128 logit differences after the context swaps. [T1069](calibration/verification.md#t1069-results).

## P819 — Isolate routed channels

**Progress** — **1/1 engine tasks complete** (T1070). **P0**

- [x] **T1070** *(DONE)* T1069. Replace only channel 9, 34 or 46 before the shared addition. Verify propagation and reject missing, repeated or shifted changes. — Only channel 46 aligned all 74 differing query coordinates and 17 logits. The other two swaps left the sum unchanged on both builds. [T1070](calibration/verification.md#t1070-results).

## P820 — Bind expert operations

**Progress** — **1/1 engine tasks complete** (T1071). **P0**

- [x] **T1071** *(DONE)* T1070. Match actual gate/up, activation, down and weighted contributions by expert ID and validate inputs, dispatch order and reduction operands on both paths. — Both builds located the first difference at expert 3 up feature 10. Down and weighted outputs differed at channels 5, 9, 34 and 46. [T1071](calibration/verification.md#t1071-results).

## P821 — Attribute expert rounding

**Progress** — **1/1 engine tasks complete** (T1072). **P0**

- [x] **T1072** *(DONE)* T1071. Compare every selected channel with independent FP64 calculations. Identify the first differences, quantify propagation and test isolated faults. — One adjacent FP16 value differed from the rounded FP64 dot. Replacing that coordinate aligned the six states, 2,049 scores and all 128 logits on both builds. [T1072](calibration/verification.md#t1072-results).

## P822 — Reconcile offline evidence

**Progress** — **1/1 engine tasks complete** (T1073). **P1**

- [x] **T1073** *(DONE)* T1072. Reconcile both test collections, archive replays and public field counts. Record remaining limits and prioritize the next reproducible checks. — Each build passed 7,421 Python and 93 Rust tests. Archives matched. The excluded FP16 gate at 1113 remained sensitive to weight precision. [T1073](calibration/verification.md#t1073-results).


## P823–P827 design and acceptance

In the current synthetic DeepSeek V3.2 decoder, the
[T1073 probe](calibration/verification.md#priorities-after-t1073)
found one ambiguous FP16 routing decision among 2,047 warm-up
tokens. The normal strict run stops in chunk 18. Keep that
failure. With seed 791 and only parameters cast, observe the
three native top-k calls and dispatch separately, then hold
the gate input fixed while comparing rounded and pre-cast
weights. A diagnostic replay cannot certify an ambiguous rank.

At zero-based query 1113, compare the original dispatch with
a replay, a permutation, a single expert replacement and its
permutation. Check all six cache tensors and the next two
outputs. Compare each backend to its own control with all
eight subsets of the changed latent, rotary and index keys.
Check reads, attention support and actual logits. Follow
the rotary-only change through eager rounding and swap the
exported context both ways. Reject missing observations,
shifted interventions and incorrect operands. Keep evidence
local to these synthetic CPU inputs and preserve the public
grades, protocol, production code and strict cutoff. Revisit
the attribution if any of the paired controls diverge.

## P823 — Observe the ambiguous gate

**Progress** — **1/1 engine tasks complete** (T1074). **P0**

- [x] **T1074** *(DONE)* T1073. Check the live rankings, mask, bias, dispatch and strict rejection. Reproduce the three cutoff gaps with token and weight controls. — Both builds isolated slot 25 in chunk 18. All three gaps matched and the live rank still failed strict validation. [T1074](calibration/verification.md#t1074-results).

## P824 — Isolate one warm-up assignment

**Progress** — **1/1 engine tasks complete** (T1075). **P0**

- [x] **T1075** *(DONE)* T1074. Replay both expert sets in two orders. Check the write locations and compare the native boundary and both first evictions against untouched runs. — Reordering either set preserved all states and logits. Substituting expert 6 for 8 changed 69 boundary logits, then 77 native and 71 exported logits. [T1075](calibration/verification.md#t1075-results).

## P825 — Separate the past cache states

**Progress** — **1/1 engine tasks complete** (T1076). **P0**

- [x] **T1076** *(DONE)* T1075. Intervene on every subset at position 1113. Verify expanded keys and values, scores, support, contexts and logits per backend. — Both builds checked eight subsets on each path. The index key alone changed just score 1113. The rotary key alone changed 13 exported logits. [T1076](calibration/verification.md#t1076-results).

## P826 — Trace the rotary-only change

**Progress** — **1/1 engine tasks complete** (T1077). **P0**

- [x] **T1077** *(DONE)* T1076. Compare rounded FP64 references with the actual eager stages and swap exported contexts in both directions. Test isolated faults. — Native retained one probability difference and no context change. Export crossed one FP16 midpoint and both context swaps reproduced all donor logits. [T1077](calibration/verification.md#t1077-results).

## P827 — Reconcile offline evidence

**Progress** — **1/1 engine tasks complete** (T1078). **P1**

- [x] **T1078** *(DONE)* T1077. Reconcile the full collections, Rust tests, numerical replays and public matrix in both environments. Record limits and prioritize reproducible next steps. — Each build passed 7,427 Python and 93 Rust tests. Archives matched. Separate FP16 casts changed two router decisions hidden by the joint cast at seed 791. [T1078](calibration/verification.md#t1078-results).


## P828–P832 design and acceptance

The [T1078 probe](calibration/verification.md#priorities-after-t1078)
showed that jointly rounding a 7,168-wide projection to FP16
can hide two changes visible when rounding one operand at a time.
The current 12-expert decoder checks cannot establish behavior
for the published 256-expert gates. Exercise just the official
V3, R1 and V3.2 routers offline, with the pinned declarations,
one CPU thread and identical synthetic draws. Reuse the live
three-ranking check. Independently sort in FP64 before and after
rounding. Preserve the strict 1e-6 group and expert cutoffs.

At seed 791 check the zero-based rows 85 and 148, then compare
six seeds without counting repeated configurations or backends
as additional rows. Distinguish group changes from replacements
within the same groups. Check the exported graph on the same
operands before expanding to a decoder. Reject missing rankings,
bad masks, ambiguous boundaries and incorrect per-slot weights.
Keep public grades, protocols, checkpoint claims and kernel
costs unchanged. Revisit any discrepancy on its exact inputs.

## P828 — Validate the full native routers

**Progress** — **1/1 engine tasks complete** (T1079). **P0**

- [x] **T1079** *(DONE)* T1078. Bind the pinned declarations to the official gates and check FP32, FP16 and BF16 projections, FP32 bias, three rankings, masks and unbiased normalized slot weights against independent references. — Both builds passed nine native cases and the fault controls. BF16 changed four group sets and twelve expert sets on the shared seed. [T1079](calibration/verification.md#t1079-results).

## P829 — Separate operand rounding

**Progress** — **1/1 engine tasks complete** (T1080). **P0**

- [x] **T1080** *(DONE)* T1079. Isolate input, weight and joint FP16 casts for V3.2. Check every changed group and expert ID and the original near-cutoff gap at row 148. — Only the input cast swapped groups at row 85. Only the weight cast swapped experts at row 148. The original expert gap was 1.15242e-6. [T1080](calibration/verification.md#t1080-results).

## P830 — Check additional seeds and cutoffs

**Progress** — **1/1 engine tasks complete** (T1081). **P0**

- [x] **T1081** *(DONE)* T1080. Compare both low precisions over seeds 791–796 by group and expert set. Separate within-group changes and require ambiguous group and expert controls to fail. — Across 1,536 V3.2 rows FP16 changed three expert sets and BF16 changed 33. BF16 also changed groups alone once. Both strict cutoff controls passed. [T1081](calibration/verification.md#t1081-results).

## P831 — Replay exported routers

**Progress** — **1/1 engine tasks complete** (T1082). **P0**

- [x] **T1082** *(DONE)* T1081. Check the exported parameter and bias, ranking operands, selections and weights against eager and the original and rounded FP64 controls. Exercise isolated faults. — All 26 checks passed in both environments. Independent exported gates matched native rankings and outputs exactly and localized in-place mutations. [T1082](calibration/verification.md#t1082-results).

## P832 — Reconcile evidence and choose follow-ups

**Progress** — **1/1 engine tasks complete** (T1083). **P1**

- [x] **T1083** *(DONE)* T1082. Reconcile both full collections, Rust, numerical replays and the native matrix. Document limits and prioritize next steps from reproducible evidence. — Each build passed 7,453 Python and 93 Rust tests. Archives matched. V2 seed 792 changed groups with the row count at an ambiguous cutoff. [T1083](calibration/verification.md#t1083-results).


## P833–P837 design and acceptance

The [T1083 probe](calibration/verification.md#priorities-after-t1083)
found a V2 group change at seed 792, row 181 when only the
row count changed. At seed 795, row 126, the 256-row FP32
gap exceeded 1e-6 while the original FP64 gap did not.
The existing three-ranking sigmoid check cannot verify either
the two rankings of V2 or the direct top-six choice of V2-Lite.

Extend the offline router tests only. Use the pinned full
dimensions, synthetic tensors, one CPU thread and independent
FP64 sorting on original and rounded operands. For V2 verify
the three highest group maxima and zero masking. For Lite
keep the unused grouping fields in the declaration check.
Check global softmax and scaled, unnormalized slot weights on
both. Keep strict rejection at group or expert gaps at most
1e-6. In the diagnostic count the union of affected rows once,
including when one path alone crosses the boundary. Compare
the same rows in eager and export without inflating denominators.

Run in both locked and source environments. This work cannot
establish released checkpoint behavior or top-k kernel costs.
Keep public grades, schemas and downstream consumers unchanged.

## P833 — Verify full V2 and V2-Lite routing

**Progress** — **1/1 engine tasks complete** (T1084). **P0**

- [x] **T1084** *(DONE)* T1083. Bind both pinned declarations to the effective configuration and official router. Check stable seed 793 at three precisions against FP64. Reject missing rankings, incorrect scores, masks, IDs and renormalized weights. — Both builds passed all 34 gate tests. Seed 793 had no ambiguous rows. BF16 changed four V2 and two Lite expert sets. [T1084](calibration/verification.md#t1084-results).

## P834 — Replay both exported gates

**Progress** — **1/1 engine tasks complete** (T1085). **P0**

- [x] **T1085** *(DONE)* T1084. Check independent exported parameters and projections, softmax, ranking operands, IDs and outputs against eager. Exercise isolated export faults and keep the existing V3 bias controls. — All 36 tests passed in each environment. Export matched eager exactly and detected all four faults per gate. [T1085](calibration/verification.md#t1085-results).

## P835 — Locate batch-sensitive V2 decisions

**Progress** — **1/1 engine tasks complete** (T1086). **P0**

- [x] **T1086** *(DONE)* T1085. Separate projection rounding and softmax at seeds 792 and 795. Replay the same rows at seven batch sizes on both paths. Reject ambiguity in any reference or observation. — Both builds matched eager on fourteen exports. Strict comparison rejected both boundary rows at every tested size, even when the live gap exceeded 1e-6. [T1086](calibration/verification.md#t1086-results).

## P836 — Reconcile V2 selections across six seeds

**Progress** — **1/1 engine tasks complete** (T1087). **P0**

- [x] **T1087** *(DONE)* T1086. Compare the two gates over seeds 791–796 in FP32, FP16 and BF16 on both paths. Pin exclusions and changes per row and compare eligible IDs with FP64 on rounded inputs. Keep strict failures distinct from diagnostics. — Both builds passed 75 gate tests. FP16 changed 3 V2 and 1 Lite expert sets on eligible rows, BF16 changed 25 and 17. No eligible rounded-reference conflicts. [T1087](calibration/verification.md#t1087-results).

## P837 — Recheck the matrix and prioritize follow-ups

**Progress** — **1/1 engine tasks complete** (T1088). **P1**

- [x] **T1088** *(DONE)* T1087. Reconcile both Python collections, Rust, numerical archives and public fields. Document limits and select further checks from reproducible discrepancies. — Each environment passed 7,502 Python and 93 Rust tests. Archives matched. A BF16 down projection differed even though both reduced outputs matched. [T1088](calibration/verification.md#t1088-results).


## P838–P842 design and acceptance

The [T1088 experiment](calibration/verification.md#priorities-after-t1088)
found a V2 BF16 down projection difference hidden by the
output cast. V2 and Lite also showed FP16 changes before
and after the down projection. Gate-only tests miss both.
Use the existing CPU product recorder with both dispatch
shapes. Keep the V3.2 checks intact. No new production API
or backend is needed to replay these observed operations.

Use the pinned V2 and Lite declarations, gate seed 793,
expert seed 797 and two three-token sequences from T1088.
Keep the published hidden size, routing and expert counts.
Reduce the intermediate width to eight per expert after
checking the declarations. Test FP32, FP16 and BF16 on
rounded inputs and synthetic weights. Check offsets with
integer counts, gather each slot independently in FP64
and follow the actual precision of the weighted sum.
Use exact checks within each implementation and tolerance
bounds for FP64 comparisons. Separate CPU observations from
portable controlled perturbations. Reject missing evidence
and isolated faults before relying on final output equality.

Run offline on the lock and the local Transformers source.
These are reduced-width block checks with no released weights.
Preserve public matrix grades and protocol boundaries.

## P838 — Verify V2 and Lite sparse blocks

**Progress** — **1/1 engine tasks complete** (T1089). **P0**

- [x] **T1089** *(DONE)* T1088. Verify the two declarations, all 36 slots, repeated experts, grouped offsets and inverse order. Check packed and down operands, FP32 reduction and shared addition against independent FP64 calculations. Compare eager, batched and grouped outputs. Reject isolated dispatch and evidence faults. — Both builds passed eight new cases and three adjacent controls. All 36 slots and both reduced-width MLPs matched their checks for each cast. [T1089](calibration/verification.md#t1089-results).

## P839 — Isolate FP16 projection rounding

**Progress** — **1/1 engine tasks complete** (T1090). **P0**

- [x] **T1090** *(DONE)* T1089. Hold IDs and weights fixed. Cross the two activated inputs with both down products. Check the cast and shared output at each substitution, including controlled gate and up changes. Distinguish overlapping effects. — Ten tests passed per build. Swapping only activations changed 545 V2 and six Lite output elements. Switching only the down kernel changed one and zero. [T1090](calibration/verification.md#t1090-results).

## P840 — Expose the BF16 midpoint before reduction

**Progress** — **1/1 engine tasks complete** (T1091). **P0**

- [x] **T1091** *(DONE)* T1090. Reproduce the eight-term V2 dot product and its adjacent values. Check both FP32 sums, the BF16 cast and shared addition. Reject a wrong channel, missing evidence and a visible perturbation without inferring kernel order. — Eleven tests passed per build. The routed cast changed at steps 2, 9 and 17. Only step 17 changed the final value. [T1091](calibration/verification.md#t1091-results).

## P841 — Replay exported V2 expert operations

**Progress** — **1/1 engine tasks complete** (T1092). **P1**

- [x] **T1092** *(DONE)* T1091. Export private batched copies on zeros. Replay both blocks at all three precisions and compare the live rankings, products, reduction and shared result. Reject modified parameters or intermediate operations. — Both builds passed all 20 block tests. Six exported blocks matched natively. A hidden BF16 change failed at the down product. [T1092](calibration/verification.md#t1092-results).

## P842 — Reconcile verification coverage

**Progress** — **1/1 engine tasks complete** (T1093). **P1**

- [x] **T1093** *(DONE)* T1092. Reconcile both complete Python collections, Rust, numerical archives, pinned configurations and native fields. Record remaining evidence gaps and prioritize the next reproducible discrepancies. — Each build passed 7,522 Python and 93 Rust tests. All replays matched. Full-width single-expert probes and eager updates exposed separate rounding effects. [T1093](calibration/verification.md#t1093-results).


## P843–P847 design and acceptance

The [T1093 probes](calibration/verification.md#priorities-after-t1093)
showed two gaps in the current V2 and Lite checks. Width eight
misses the published projection dimensions. A final FP64
tolerance also accepts multiple reductions, even with identical
down products on Lite BF16. Keep the probes in the existing
expert tests. No new backend, protocol or checkpoint access is
needed to observe the official CPU operations.

Use the pinned configurations and T1089 inputs. Bind each
occurrence by expert and token before looking up its live slot.
At published widths, test two repeated inputs per model with
synthetic FP16 and BF16 operands. Compare to an independent
FP64 calculation on those rounded operands. For all 36 slots
of each narrow block, compare FP32, FP16 and BF16 eager updates
exactly, then use fixed products and controlled rounding cases
to test each reduction choice separately. Keep CPU-specific
counts in the calibration record. Require independent positive,
missing and corrupted evidence checks on both environments.
An isolated expert excludes the rest of the bank. A shared MLP
alone excludes the sparse sum. Preserve public field grades.

## P843 — Check a repeated expert at published width

**Progress** — **1/1 engine tasks complete** (T1094). **P0**

- [x] **T1094** *(DONE)* T1093. Bind V2 expert 43 and Lite expert 4 to both rows, slots and FP32 weights. Verify shapes, parameter count and the three native paths against FP64. Reject reordered inputs, missing occurrences and unit weights. — Both builds passed all four cases. Exact FP32 checks caught a Lite BF16 weight swap hidden by output tolerance. [T1094](calibration/verification.md#t1094-results).

## P844 — Verify every eager update

**Progress** — **1/1 engine tasks complete** (T1095). **P0**

- [x] **T1095** *(DONE)* T1094. Match both linear operands, activation, multipliers and every index_add_ accumulator to the active expert and live destinations. Reject missing or duplicated updates, wrong slots and a changed intermediate accumulator. — All 32 block tests passed per build. Every eager projection, update and accumulator matched across all 36 slots in each case. [T1095](calibration/verification.md#t1095-results).

## P845 — Separate three rounding decisions

**Progress** — **1/1 engine tasks complete** (T1096). **P0**

- [x] **T1096** *(DONE)* T1095. Hold eager products fixed and isolate casting each term, adding in the input dtype and switching to expert order. Compare both native endpoints including the shared addition. Exercise each transition with a controlled example. — Both builds passed 38 block tests. Each controlled channel changed at just one transition. Fixed products matched both native endpoints. [T1096](calibration/verification.md#t1096-results).

## P846 — Check both shared widths

**Progress** — **1/1 engine tasks complete** (T1097). **P1**

- [x] **T1097** *(DONE)* T1096. Confirm the official shared MLP uses twice the published width. Check each half against an independent FP64 contribution on the repeated inputs, including a missing half and a swapped down slice. — Both builds passed 42 expert tests. V2 and Lite shared MLPs matched both FP64 halves and rejected missing or swapped slices. [T1097](calibration/verification.md#t1097-results).

## P847 — Reconcile verification coverage

**Progress** — **1/1 engine tasks complete** (T1098). **P1**

- [x] **T1098** *(DONE)* T1097. Reconcile complete test collections, Rust, pinned configurations, numerical archives and native fields. Measure remaining limitations and prioritize the next reproducible checks. — Each build passed 7,544 Python and 93 Rust tests. All replays matched. Reversing eleven local experts changed eager addition order with every down vector fixed. [T1098](calibration/verification.md#t1098-results).


## P848–P852 design and acceptance

The [T1098 probes](calibration/verification.md#priorities-after-t1098)
show that one isolated expert misses eleven of the twelve
routed occurrences on the chosen two rows. Reversing the bank
can change eager sums even with identical down vectors. Two
half-width projections can also change the shared output.
That probe adds the shared output manually, leaving the
official parent call unchecked at published widths.

Use the existing offline V2 and Lite fixtures, FP16 and BF16,
and the three official CPU implementations. Keep full router
dimensions. Allocate only the eleven active experts, seeded
by the original IDs. Check both token rows against independent
FP64 calculations on the rounded inputs. Keep the native
slot multipliers exact and separate changes to the order of
addition from changes to its operands. For the parent, remap
IDs only as the experts receive them. Recheck the gate on
the actual two-row batch since its arithmetic can depend on
batch shape. Test missing and corrupted observations as well
as restored controls in both environments. No new protocol,
checkpoint or public field promotion follows from these probes.

## P848 — Verify twelve routed occurrences

**Progress** — **1/1 engine tasks complete** (T1099). **P0**

- [x] **T1099** *(DONE)* T1098. Bind all twelve live slots to eleven original IDs, their FP32 weights and published-width synthetic matrices. Check each down vector and routed sum. Reject missing slots, bad inverse mappings and misplaced weights. — Both builds passed 46 expert tests. Each of the twelve projections matched its original expert reference. Corrupting a single down matrix failed. [T1099](calibration/verification.md#t1099-results).

## P849 — Verify reversed local expert numbering

**Progress** — **1/1 engine tasks complete** (T1100). **P0**

- [x] **T1100** *(DONE)* T1099. Reverse the expert bank and local IDs together. Match slot products and every eager update in both orders. Replay reductions on fixed vectors and reject a reversal without the matching matrices. — Both builds reproduced every slot vector and both eager reductions exactly. Reversing IDs without matrices failed all four cases. [T1100](calibration/verification.md#t1100-results).

## P850 — Isolate shared down projection rounding

**Progress** — **1/1 engine tasks complete** (T1101). **P0**

- [x] **T1101** *(DONE)* T1100. Hold the observed activation fixed. Compare full and split FP64 products, one final cast, rounded partials and native split projections. Use controls that distinguish arithmetic from lost or swapped slices. — Both builds passed 52 expert tests. Full and split FP64 agreed. Partial rounding changed 3,818 V2 BF16 elements and 1,525 on Lite. [T1101](calibration/verification.md#t1101-results).

## P851 — Rejoin the official MoE parent

**Progress** — **1/1 engine tasks complete** (T1102). **P1**

- [x] **T1102** *(DONE)* T1101. Run the official parent with the original gate, compact active bank and published shared width. Bind both operands and output to the two-row call. Detect missing dispatch, changed normalization and omitted shared output. — Both builds passed 56 expert tests. All three paths matched both parent operands and their sum. The full candidate pool stayed intact. [T1102](calibration/verification.md#t1102-results).

## P852 — Reconcile coverage and prioritize remaining gaps

**Progress** — **1/1 engine tasks complete** (T1103). **P1**

- [x] **T1103** *(DONE)* T1102. Reconcile both Python collections, Rust, archived numerical profiles, pinned configurations and native fields. Record limitations and rank the next checks from measured results. — Both builds passed 7,558 Python and 93 Rust tests. All replays matched. The near-cutoff probe changed three experts and stayed excluded. [T1103](calibration/verification.md#t1103-results).


## P853–P857 design and acceptance

The [T1103 measurements](calibration/verification.md#priorities-after-t1103)
expose three gaps. The strict gate excludes ambiguous rows
but gives no estimate of how much a changed selection matters.
The published-width parent check covers a pair of rows only.
A single row leaves five experts idle and can change FP32
multipliers even when the final low-precision sum is identical.

Reuse the two pinned V2 configurations and the existing offline
synthetic operands. Keep the official full gate, preserve global
softmax scores and compare original IDs across calls. For the
FP32 cutoff cases, use isolated FP64 projections for the union
of the two selections. Treat substitutions as diagnostics and
keep strict exclusions. For FP16 and BF16, bind the parent and
both branches to each call, then replay with one operand changed.
Check both grouped products against counts in the local bank.
Include missing evidence, single edits and restored controls.
Allow platform differences in projection order. Exercise a
forced switch and a hidden edit even on hosts whose batch
shapes produce identical scores. Use locked and source builds.
Avoid new runtime options, protocol changes and field promotions.

## P853 — Separate expert selection and score effects

**Progress** — **1/1 engine tasks complete** (T1104). **P0**

- [x] **T1104** *(DONE)* T1103. Replay the two V2 cutoff rows alone and in pairs. Check routed contributions against independent slot sums, separate selection from score effects and reject missing or misweighted experts. Preserve strict exclusions. — Both builds passed three cutoff cases. The forced replacement moved the sum from 1.5 to 2.1. Both measured rows stayed excluded. [T1104](calibration/verification.md#t1104-results).

## P854 — Check parent outputs across row counts

**Progress** — **1/1 engine tasks complete** (T1105). **P0**

- [x] **T1105** *(DONE)* T1104. Verify each single-row parent call on the eleven-expert bank, then replay the pair using single-row FP32 multipliers. Check projections, reductions and the shared sum on all three implementations. — Eight parent tests passed in both builds. Replaying single-row factors on fixed pair projections matched all 24 calls exactly. [T1105](calibration/verification.md#t1105-results).

## P855 — Check idle experts and grouped offsets

**Progress** — **1/1 engine tasks complete** (T1106). **P0**

- [x] **T1106** *(DONE)* T1105. Compare the eleven-expert and compact six-expert banks per row. Check both grouped offsets including empty ranges. Reject missing products, shifted boundaries and incorrect remapping. — Both builds passed 29 checks. Removing five idle experts preserved all 24 results. Each grouped product rejected an internal boundary shift. [T1106](calibration/verification.md#t1106-results).

## P856 — Detect hidden dispatch edits

**Progress** — **1/1 engine tasks complete** (T1107). **P1**

- [x] **T1107** *(DONE)* T1106. Inject an FP32 multiplier edit at the live dispatch boundary. Require detection even if rounding hides the edit in the parent output. Confirm the original call after removing the edit. — Both builds passed 24 tests. All twelve hidden substitutions and twelve missing multiplications failed the new checks. [T1107](calibration/verification.md#t1107-results).

## P857 — Reconcile verification results

**Progress** — **1/1 engine tasks complete** (T1108). **P1**

- [x] **T1108** *(DONE)* T1107. Reconcile both complete test collections, native fields, pinned configuration digests and numerical archives. Identify the next checks using measured gaps. — Each build passed 7,582 Python and 93 Rust tests. The native rebuild and 410 profiles matched. Rounding the V3.2 bias changed three BF16 expert sets in 1,536 synthetic rows. [T1108](calibration/verification.md#t1108-results).


## P858–P862 design and acceptance

[T1108](calibration/verification.md#t1108-results) found that
the five prepared backbones use BF16 gate matrices while their
official constructors start in FP32. A whole-module cast can
also round a V3.2 selection buffer. On the current CPU that
changed three selected sets and reordered 35 stable BF16 rows.
A new slot order can alter both the normalization denominator
and the sum of expert contributions. A matching final tensor
can hide either change.

Use the archived config and authenticated tensor headers to
identify original layers and storage. Compare both complete
meta models before running synthetic CPU controls. Keep the
full gate dimensions and replay its actual slots on a reduced
expert width. Compare ID-aligned products, FP32 factors, live
reductions and parent outputs separately. Allow different
unsorted top-k orders across platforms. Include controlled
permutations, single edits, missing evidence and restored
runs. Use both Transformers builds. Keep ambiguous cutoffs
excluded and separate header, synthetic and release evidence.
No protocol, runtime or public field changes are planned.

## P858 — Verify every backbone gate

**Progress** — **1/1 engine tasks complete** (T1109). **P0**

- [x] **T1109** *(DONE)* T1108. Check layer names, roles, dimensions and dtypes for all 259 matrices and their correction buffers. Separate extra prediction layers. Reject a changed dtype and a missing buffer. Replay rounded matrices widened to FP32. — Both builds passed seven checks for 259 BF16 backbone matrices, 174 FP32 buffers and three extra prediction layers. [T1109](calibration/verification.md#t1109-results).

## P859 — Separate selection and normalization

**Progress** — **1/1 engine tasks complete** (T1110). **P0**

- [x] **T1110** *(DONE)* T1109. Isolate V3.2 bias rounding over six seeds in BF16 and FP16. Compare groups, sets, permutations, denominators and aligned multipliers. Check both FP16 input-only cutoff cases against live and independent evidence. — Both builds passed 15 tests. Only three BF16 sets changed. The two input-only controls failed the live cutoff on this CPU. [T1110](calibration/verification.md#t1110-results).

## P860 — Trace V3.2 slot contributions

**Progress** — **1/1 engine tasks complete** (T1111). **P0**

- [x] **T1111** *(DONE)* T1110. Replay affected rows with the official batched experts. Separate changed IDs, order and factors at fixed projections. Verify cancellations including seed 793 row 169 and reject incomplete or misaligned contributions. — Thirteen V3.2 checks passed in both builds. Each substitution preserved seven common projections. A scalar control reproduced cancellation at channel 7,085. [T1111](calibration/verification.md#t1111-results).

## P861 — Verify grouped and eager parent calls

**Progress** — **1/1 engine tasks complete** (T1112). **P1**

- [x] **T1112** *(DONE)* T1111. Compare grouped and eager dispatch to batched dispatch with the same operands. Check offsets, accumulation order, shared projections and parent addition. Ensure an internal edit is visible even if the final cast hides it. — Both builds passed 110 expert tests. Sixty parent calls per build matched their own products and all six hidden edits were detected. [T1112](calibration/verification.md#t1112-results).

## P862 — Reconcile the evidence

**Progress** — **1/1 engine tasks complete** (T1113). **P1**

- [x] **T1113** *(DONE)* T1112. Reconcile both test collections, native field counts, configuration digests and numerical archives. Record measured gaps and rank follow-up work. — Both builds passed 7,634 Python and 93 Rust tests. The native rebuild and 410 profiles matched. Six single-row parent calls at width 2,048 matched isolated down projections. [T1113](calibration/verification.md#t1113-results).


## P863–P867 design and acceptance

[T1113](calibration/verification.md#t1113-results) exercised the
published V3.2 intermediate width on one synthetic token. The
current regression uses width eight. It cannot detect a faulty
mapping into the nine-expert bank or explain the observed
projection cancellations. Two other BF16 substitutions and
multiple tokens in the same bank still need direct checks.

Retain the full gate, run one compact BF16 bank at a time and
key isolated FP64 references by original ID. Keep the per-row
factors separate from those recorded in the batch. Verify
the official parent and all three dispatch implementations
with exact comparisons on the same operands. Use a controlled
second token to exercise repeated experts within the memory
budget. On the reduced block, isolate the two projection
kernels and test explicit rounding orders without prescribing
a backend's unsorted top-k order. Include missing, edited and
restored inputs. Run offline on both Transformers builds.
Synthetic comparisons cannot resolve checkpoint totals, FP8
weights or opaque kernel costs. Preserve the public protocols.

## P863 — Verify published-width projections

**Progress** — **1/1 engine tasks complete** (T1114). **P0**

- [x] **T1114** *(DONE)* T1113. Check the original IDs, dimensions, parameter totals and isolated BF16 projections against FP64 for the three substitutions and the shared branch. Reject missing and swapped references. — Both builds passed 15 checks. All 27 isolated experts per kernel and the three shared projections agreed with FP64 within 0.013. [T1114](calibration/verification.md#t1114-results).

## P864 — Verify the compact V3.2 parent

**Progress** — **1/1 engine tasks complete** (T1115). **P0**

- [x] **T1115** *(DONE)* T1114. Check both correction buffers and all three kernels on each nine-expert bank. Verify ID remapping, slot factors, shared addition and replayed batch factors. Detect missing experts and corrupted dispatch. — Each build passed 12 checks. All 1,032,192 down elements in the 18 dispatches matched their isolated projections. Duplicate idle IDs now fail. [T1115](calibration/verification.md#t1115-results).

## P865 — Isolate projection rounding

**Progress** — **1/1 engine tasks complete** (T1116). **P1**

- [x] **T1116** *(DONE)* T1115. Exchange FP16 packed projections in both directions, test cancellation and reproduce the BF16 channel 937 midpoint with explicit FP32 orders. Check the effects through the parent. — Each build passed 22 checks including 40 projection exchanges. Explicit sums reproduced the FP16 cancellation. The BF16 endpoint edit changed only channel 937. [T1116](calibration/verification.md#t1116-results).

## P866 — Compare paired and single tokens

**Progress** — **1/1 engine tasks complete** (T1117). **P1**

- [x] **T1117** *(DONE)* T1116. Compare a pair with its separate calls on the same published-width bank. Check repeated experts, idle offsets, the shared branch and fixed-factor replay. Detect a token mix-up. — Both builds passed all 228 gate and expert tests. Single-token factors accounted for every parent difference across all six pairs per kernel. [T1117](calibration/verification.md#t1117-results).

## P867 — Reconcile measurements

**Progress** — **1/1 engine tasks complete** (T1118). **P1**

- [x] **T1118** *(DONE)* T1117. Reconcile both collections and pinned field counts, replay archived numerical evidence and prioritize further checks from the remaining gaps. — Each build passed 7,655 Python and 93 Rust tests. All 410 profiles and the native rebuild matched. The synthetic FP8 probe found that an incomplete scale grid can preserve the full output shape. [T1118](calibration/verification.md#t1118-results).


## P868–P872 design and acceptance

[T1118](calibration/verification.md#t1118-results) found that
the current Transformers CPU reverse converter can return a
full-sized tensor after an expert or a column of scales goes
missing. The pinned header checks already validate physical
shapes. The synthetic conversion checks cover 2D tiles and
do not associate a stacked bank's grid with each original ID.

Use the pinned V3.2 settings, deterministic BF16 matrices and
a 128 × 128 reference independent of the returned grid. Check
scale ownership before calling the reverse operation. Compare
E4M3 bytes and reconstructed products at published width, then
propagate both observed rounding endpoints with unchanged gate
factors. Exercise separate physical projections and stacked
storage on selected experts before allocating a full converted
bank. Include intact, missing, edited and restored controls.
Run offline with both Transformers builds. Keep synthetic
evidence separate from released weights, dynamic activation
quantization, hardware kernel costs and public protocols.

## P868 — Validate expert scale ownership

**Progress** — **1/1 engine tasks complete** (T1119). **P0**

- [x] **T1119** *(DONE)* T1118. Reject missing, broadcast, truncated and exchanged grids. Check UE8M0 values, exponent bytes, FP32 scales and zero tiles independently. — Both builds passed all three scale representations and rejected missing, truncated and swapped grids before reversal. [T1119](calibration/verification.md#t1119-results).

## P873 — Match single-row shared operands

**Progress** — **1/1 engine tasks complete** (T1124). **P0**

[Ubuntu CI](https://github.com/yuxuetr/llm-dag-tracer/actions/runs/53165949369)
reported 50 failures on the published revision. Two of these
compared a V2 single-row shared output to a slice of a separate
batch operation. Fix this independent prerequisite before the
FP8 parent replay. Keep separate references by input shape,
retain exact additions and require the same FP64 bounds. Check
with a controlled one-step difference and a corrupted output.
Leave ambiguous routing decisions visible.

- [x] **T1124** *(DONE)* T1119. Validate the V2 and V2-Lite single-row shared branch on the actual row shape, including fixed-factor replay. — All ten local cases passed on both builds after reproducing both precision failures. Ubuntu confirmation requires a fresh run. [T1124](calibration/verification.md#t1124-results).


## P869 — Check original-width FP8 conversion

**Progress** — **1/1 engine tasks complete** (T1120). **P0**

- [x] **T1120** *(DONE)* T1119. Verify both projections of expert 208, isolate their effects, and check the channel 2,053 BF16 rounding boundary against independent sums. — Both builds matched all 44,040,192 E4M3 codes and checked three reconstruction variants against FP64. A one-bit weight edit failed. [T1120](calibration/verification.md#t1120-results).

## P870 — Replay the rounding endpoints

**Progress** — **1/1 engine tasks complete** (T1121). **P0**

- [x] **T1121** *(DONE)* T1120. Substitute each endpoint through the official parent with fixed factors. Separate the slot, reduction and shared addition, including the idle expert control. — Both builds detected the single FP32 slot difference. The two BF16 sums agreed and a larger control edit reached only parent channel 2,053. [T1121](calibration/verification.md#t1121-results).

## P871 — Compare physical and stacked expert conversion

**Progress** — **1/1 engine tasks complete** (T1122). **P1**

- [x] **T1122** *(DONE)* T1121. Compare separate gate, up and down conversions by original expert ID against stacked packed matrices. Detect a wrong split, missing or swapped expert and idle-slot damage. — Both builds matched 88,080,384 weight bytes, 5,376 scales and all BF16 elements for six separate matrices and two stacked banks. [T1122](calibration/verification.md#t1122-results).

## P874 — Recompute FP64 routing margins

**Progress** — **1/1 engine tasks complete** (T1125). **P0**

Four more assertions in the P873 run compare FP64 margins
with constants from a different machine. The observed scores
changed without crossing the original strict decision threshold.
Use scalar dot products on the same row and weight values.
For V3.2 recompute the competing sigmoid scores plus bias. For
V2 compute all group maxima after global normalization. Check
both sides of the 1e-6 cutoff, keep exact candidate IDs and
the existing 1e-13 margin bound. Do not suppress ambiguous rows.

- [x] **T1125** *(DONE)* T1122. Replace four recorded FP64 margin expectations with independent scalar references. Reject stale margins and swapped operands before the final collection replay. — Six tests passed per local build. Both V2 seeds agreed at all seven batch sizes and the V3.2 threshold classifications matched. [T1125](calibration/verification.md#t1125-results).


## P875 — Diagnose full-router ambiguity across hosts

**Progress** — **1/1 engine tasks complete** (T1126). **P0**

Seven Ubuntu failures share two FP16 ranking boundaries.
Local reductions on both builds did not reproduce either
rejection. The exception currently identifies the affected
stage and row only. On strict rejection record the two
candidate IDs, scores, live margin and digests of the row,
gate weights and bias. Verify the diagnostics on forced
group and expert cutoffs, with a changed operand and a
missing trace. Preserve the exception and every threshold.

- [x] **T1126** *(DONE)* T1125. Attach reproducible operand evidence to full-gate cutoff failures for the next Linux comparison. — Seven checks passed per build. Two controlled ambiguities retained their strict rejection with operand digests. Neither Ubuntu boundary reproduced locally. [T1126](calibration/verification.md#t1126-results).


## P872 — Reconcile measured coverage

**Progress** — **1/1 engine tasks complete** (T1123). **P1**

- [x] **T1123** *(DONE)* T1122. Reconcile both test collections and pinned fields, replay archived numerical evidence and prioritize the remaining verification gaps. — Each local build passed 7,668 Python and 93 Rust tests. The native rebuild and 410 profiles matched. The 50 Ubuntu failures on the previous revision remain separately tracked. [T1123](calibration/verification.md#t1123-results).


## P876–P880 design and acceptance

[The last comparison](calibration/verification.md#ubuntu-comparison-and-next-priorities)
found seven full-gate and 37 indexed failures beyond the six
shared-output and FP64 checks under retest. The local Linux
x86_64 CPU probe already differs from macOS in both FP16 input
and weight digests at seeds 795 and 796. Both bias digests
match. Separate generated data, projections and selection
before interpreting changed coordinates. Keep 1e-6 strict,
require valid winners, and retain single-edit and missing
evidence controls. Use fixed-operand replays on Linux and
both local Transformers builds. Distinguish CPU emulation
from the hosted Ubuntu job. No checkpoint downloads, new
production dependencies or public schema changes.

## P876 — Recompute query 1113 from the captured row

**Progress** — **1/1 engine tasks complete** (T1127). **P0**

- [x] **T1127** *(DONE)* T1123. Check the live FP32 gap and both FP64 projections independently. Preserve the exact group and expert boundary, the strict rejection and the unrounded counterfactual. — Both local builds and Linux passed two rank controls with the original strict rejection. [T1127](calibration/verification.md#t1127-results).

## P877 — Isolate full-width routing inputs

**Progress** — **1/1 engine tasks complete** (T1128). **P0**

- [x] **T1128** *(DONE)* T1127. Compare seeded and fixed operands at rows 74 and 129. Separate strict rejection on the original batch from stable replay for normalization and parent checks. Exercise both sides of the boundary. — Both builds passed 161 tests. The 27 Linux controls include all 13 previous full-router and expert failures. [T1128](calibration/verification.md#t1128-results).

## P878 — Locate the first warmup disagreement

**Progress** — **1/1 engine tasks complete** (T1129). **P0**

- [x] **T1129** *(DONE)* T1128. Identify the first divergent layer, global query, competing IDs and margin across 64-token chunks, including strict ambiguities and a short last chunk. Reject missing and corrupted observations. — Each macOS build passed 26 checks. Matched inputs cleared the two isolated Linux cases. Other host differences remain under review. [T1129](calibration/verification.md#t1129-results).

## P879 — Recheck downstream effects on matched operands

**Progress** — **1/1 engine tasks complete** (T1130). **P0**

- [x] **T1130** *(DONE)* T1129. Replay the query 1113 intervention through native and exported paths. Localize remaining host-dependent observations with matched controls and verify that adjacent cache slots stay unchanged. — All 12 cutoff and forced-prefix cases passed on macOS and the Linux CPU probe. Both local builds rejected a midpoint-crossing edit. [T1130](calibration/verification.md#t1130-results).

## P880 — Reconcile the cross-host evidence

**Progress** — **1/1 engine tasks complete** (T1131). **P1**

- [x] **T1131** *(DONE)* T1130. Recheck affected suites, inventory remaining failures and distinguish local, Linux CPU and hosted results. Prioritize unresolved routing gaps before nine-expert FP8 reconstruction. Keep synthetic evidence separate from public field coverage. — Both macOS builds passed all 511 affected cases. The Linux sample passed 55 of 79, including 28 previous failures. Two new ambiguous comparisons require T1132. [T1131](calibration/verification.md#t1131-results).


## P881 — Separate query 1383 rejections

**Progress** — **1/1 engine tasks complete** (T1132). **P0**

The two newly failing cases in [T1131](calibration/verification.md#t1131-results)
share the same FP16 gate input. Replay the original sampler
as a mandatory full positive control in both policies. Also
test matched draws and independently rank the live and
pre-cast weight projections on that input. Require the exact
strict rejection at the affected stage if and only if its
measured margin is ambiguous. Check the full position lists
and crossed gate effects on every unambiguous path. Reject
an unrelated error, missing row or incorrect boundary.
Do not count a rejected path as a complete validation.

- [x] **T1132** *(DONE)* T1131. Verify the two seed 791 boundaries on Linux and both local builds. Keep the other 22 failures visible and separate from these controls. — All six controls passed in both local builds and the Linux sample. Both Linux rejections were verified as incomplete paths. [T1132](calibration/verification.md#t1132-results).


## P882 — Check direct FP16 rounding

**Progress** — **1/1 engine tasks complete** (T1133). **P0**

The Linux T1132 replay missed a 2^-52 edit above the
midpoint at 1 + 2^-11. The current comparison casts both
FP64 tensors through the same backend. Use the standard
binary16 encoder directly on the FP64 scalars. Preserve
the FP64 bound, verify even and odd ties on both sides
and rerun the native and exported rotary interventions.

- [x] **T1133** *(DONE)* T1132. Check FP64 to binary16 rounding independently on rotary deltas and reconcile all affected test IDs. — Both macOS builds passed 515 tests each. The Linux CPU sample passed 65 of 90, including 25 of the 50 failures on main. [T1133 and next priorities](calibration/verification.md#t1133-results).

## P883–P889 design and acceptance

[T1133](calibration/verification.md#t1133-results) leaves 25 failures
in the offline Linux sample at e802b61. The 12 warmups, five context
checks, six indexed expert tests and two FP8 checks use synthetic CPU
inputs. Recheck the inputs before attributing differences to arithmetic.
Use the existing test fixtures and independent FP64 references. Keep
the 1e-6 cutoff, reject unexpected ambiguities and check every committed
result against a positive control and a single edit or missing observation.
Do not select expectations by host, skip a decoder path, change production
precision, download weights or promote this evidence to public coverage.
Report strict rejections separately from complete paths.

## P883 — Reproduce the query 819 cutoff

**Progress** — **1/1 engine tasks complete** (T1134). **P0**

- [x] **T1134** *(DONE)* T1133. Verify the FP16 constructor and parameters policies separately on seed 789. Check the measured candidate IDs and strict rejection at query 819 against an independent projection. Require a full positive control. — Both local builds passed eight tests. The Linux CPU probe confirmed the reversal at query 819. [T1134](calibration/verification.md#t1134-results).

## P884 — Replay all layer one warmup rankings

**Progress** — **1/1 engine tasks complete** (T1135). **P0**

- [x] **T1135** *(DONE)* T1134. Reconstruct both group and expert changes across seeds 789–791 from the captured inputs and independently checked weights. Preserve strict cutoffs, crossed effects, the terminal chunk, and rejection of missing or shifted rows. — Both macOS builds passed 31 checks. The Linux comparison is tracked in T1140. [T1135](calibration/verification.md#t1135-results).

## P885 — Check the context reduction

**Progress** — **1/1 engine tasks complete** (T1136). **P0**

- [x] **T1136** *(DONE)* T1135. Locate the first differing layer and coordinate in the eager probability × value product. Check native rounding against measured operands and independent arithmetic. Reject even an adjacent incorrect observation. — All five controls passed on both macOS builds and Linux. [T1136](calibration/verification.md#t1136-results).

## P886 — Reconcile context swaps and head errors

**Progress** — **1/1 engine tasks complete** (T1137). **P0**

- [x] **T1137** *(DONE)* T1136. Compare equal-input head pairs, then replay both single-layer and joint substitutions through cache, support and logits. Retain wrong-source and missing-input controls. — Both local builds passed nine tests. Linux passed all four previously failing tests and the midpoint control. [T1137](calibration/verification.md#t1137-results).

## P887 — Reproduce expert 3 projections

**Progress** — **1/1 engine tasks complete** (T1138). **P0**

- [x] **T1138** *(DONE)* T1137. Compare the actual seed 791 group and batch products at channel 34 and replay the adjacent FP16 endpoints independently. Separate observed effects from explicit interventions through the reduction and logits. — Both local builds passed nine tests. Linux passed the six previous failures and one new control. [T1138](calibration/verification.md#t1138-results).

## P888 — Match the expert 208 FP8 operands

**Progress** — **1/1 engine tasks complete** (T1139). **P0**

- [x] **T1139** *(DONE)* T1138. Check the input row and expert tensors before and after conversion on each host. Require adjacent BF16 endpoints with the original serial and split order, then replay the selected slot through the parent. — All three environments passed 18 checks including both prior FP8 failures. [T1139](calibration/verification.md#t1139-results).

## P889 — Reconcile the affected suites

**Progress** — **1/1 engine tasks complete** (T1140). **P1**

- [x] **T1140** *(DONE)* T1139. Compare the new Linux results by test ID with T1133, run the affected cases in both macOS builds and record the separate hosted status. Reassess nine-expert FP8 work after the cross-host checks. — Both local builds passed 520 tests each and Linux passed 111. Hosted main reported 26 failures before this batch. [T1140](calibration/verification.md#t1140-results).

## P890–P893 design and acceptance

The [hosted run](calibration/verification.md#t1140-results)
provides a third counterexample to fixed warmup and output
counts. Use independent projections for every complete prefix
and keep the original positions as additional scalar probes.
Verify individual rejection stages using the captured scores
and input. Compare single and paired products on their own
operands. Check the effect of an actual cache read even when
rounding hides it. All changes stay in synthetic CPU checks.

## P890 — Verify warmup changes from arithmetic

**Progress** — **1/1 engine tasks complete** (T1141). **P0**

- [x] **T1141** *(DONE)* T1140. Replace the two position profiles with independent ranks and changed-position checks. Require strict rejection for the two new cutoffs only on the matching policy, chunk, pair and margin. Test a wrong pair and an unambiguous row. — Both macOS builds and Linux passed 27 checks each. [T1141](calibration/verification.md#t1141-results).

## P891 — Separate paired and single projections

**Progress** — **1/1 engine tasks complete** (T1142). **P0**

- [x] **T1142** *(DONE)* T1141. Recompute V2 reductions using each call's own projections and multipliers. Preserve the shared sum, FP64 checks and fixed-weight replay. Test a differing product and a corrupted reduction. — Both macOS builds passed eight checks with strict per-call reductions. [T1142](calibration/verification.md#t1142-results).

## P892 — Check visible cache changes after rounding

**Progress** — **1/1 engine tasks complete** (T1143). **P0**

- [x] **T1143** *(DONE)* T1142. Check visibility, the hybrid replay and the masked negative control, then require a measurable intervention on every visible path without assuming that one BF16 edit must change logits. — Both macOS builds and the Linux probe passed three checks each. [T1143](calibration/verification.md#t1143-results).

## P893 — Reconcile hosted follow-ups

**Progress** — **1/1 engine tasks complete** (T1144). **P1**

- [x] **T1144** *(DONE)* T1143. Rerun changed cases on both builds and the offline Linux CPU. Record the remaining limits of the comparison with e802b61. — All 525 affected IDs passed per macOS build and all 116 Linux sample IDs passed. Hosted results remain separate. [T1144](calibration/verification.md#t1144-results).

## P894–P897 design and acceptance

[Main at 5d63867](https://github.com/yuxuetr/llm-dag-tracer/actions/runs/53250046754)
is the first hosted run with T1134–T1144. Compare it by ID
with the 26 failures on e802b61. Keep the offline probes
separate while the worker runs. Prioritize any remaining
counterexample when its operands become available.

[T1121](calibration/verification.md#t1121-results) put one
reconstructed expert in a BF16 bank. T1122 compared two
stored rows. Neither covers an eight-slot reduction when
all nine potential experts have undergone conversion.
Use seed 792, token 83, both correction buffers and the
published dimensions. Stream one original ID at a time
into a separate fixture. Keep the original bank tests,
the 256-way gate and the shared MLP unchanged. Evaluate
the isolated experts from separately named weight matrices
and the bank from packed matrices. This is a synthetic
CPU reconstruction experiment. It cannot establish
checkpoint values, activation quantization, fused FP8
execution or new public field coverage.

## P894 — Reconstruct the nine expert rows

**Progress** — **1/1 engine tasks complete** (T1145). **P0**

- [x] **T1145** *(DONE)* T1144. Compare all 27 physical projections with 18 packed matrices, checking E4M3 codes, UE8M0 grids and reconstructed BF16 by original ID. Exercise missing, exchanged and corrupted evidence. Verify the isolated projections against FP64. — Both macOS builds passed 13 checks covering 396,361,728 weight codes and 24,192 scales. [T1145](calibration/verification.md#t1145-results).

## P895 — Check the products consumed by the parent

**Progress** — **1/1 engine tasks complete** (T1146). **P0**

- [x] **T1146** *(DONE)* T1145. Replay both single-token selections with batched, grouped and eager experts. Check every consumed projection, factor, term, reduction and shared addition. Detect a product change even if the final output is unchanged. — Both builds passed 26 tests and rejected both edits hidden by rounding. [T1146](calibration/verification.md#t1146-results).

## P896 — Exchange active and idle roles

**Progress** — **1/1 engine tasks complete** (T1147). **P1**

- [x] **T1147** *(DONE)* T1146. Intervene on experts 208 and 89 separately. Check the idle call exactly, the selected slot against an independent replacement, the seven peers and the changed parent. Restore and recheck both calls. — All 15 FP8 tests passed per build, including six active and idle comparisons. [T1147](calibration/verification.md#t1147-results).

## P897 — Reconcile CPU and hosted results

**Progress** — **1/1 engine tasks complete** (T1148). **P1**

- [x] **T1148** *(DONE)* T1147. Reconcile the expert suite on both macOS builds, the Linux CPU sample and the available main CI results. Record tested IDs, versions, exclusions and any remaining hosted failures separately. — Each environment passed all 531 IDs including the 26 earlier hosted failures. Rust passed on main. [T1148](calibration/verification.md#t1148-results).

## P898–P900 design and acceptance

The [T1148 measurements](calibration/verification.md#t1148-results)
show why one substituted expert cannot characterize a full
reconstruction. Keep one bank in memory. Substitute isolated
projections inside the actual batched parent while holding
the input, gate, slot order and shared branch constant. For
the paired case reuse the T1117 geometry and per-call FP64
references. An expert ID can occur in different slots on the
two rows. Check both the destination and the operand before
reduction. Keep hosted conclusions tied to the pushed SHA.

## P898 — Separate single and cumulative effects

**Progress** — **1/1 engine tasks complete** (T1149). **P1**

- [x] **T1149** *(DONE)* T1148. Compare original BF16 products, only expert 208 restored and all selected experts restored under each gate. Check exact weighted sums, the idle policy and unchanged peers. Reject a missing replacement. — Four tests passed on both macOS builds. The partial and complete substitutions differed under both policies. [T1149](calibration/verification.md#t1149-results).

## P899 — Verify repeated expert destinations

**Progress** — **1/1 engine tasks complete** (T1150). **P1**

- [x] **T1150** *(DONE)* T1149. Run paired and single calls on the reconstructed bank in each mode. Check seven or eight repeated IDs, live products and destination order. Swap one repeated expert's inputs to the reduction across tokens and reject the mismatch. — Both macOS builds passed 20 cases including the repeated-expert swap control. [T1150](calibration/verification.md#t1150-results).

## P900 — Compare the hosted run by test ID

**Progress** — **1/1 engine tasks complete** (T1151). **P0**

- [x] **T1151** *(DONE)* T1150. Reconcile new local cases and the completed 5d63867 run. Identify recurring or newly failing IDs against e802b61 and prioritize any remaining counterexamples. — All 533 local IDs passed per environment. Hosted main had 12 recurring failures and one new failure. [T1151](calibration/verification.md#t1151-results).

## P901–P904 design and acceptance

[The 13 hosted failures](calibration/verification.md#t1151-results)
have three different causes to investigate. No runner profile
or wider tolerance may stand in for arithmetic. A rejected
rank is still excluded. Compare the exact scalar candidates
and the live stage. For context products require a native
replay and a bounded witness for every exception. Keep
controlled expert interventions separate from unmodified
observations. Report what the worker did not expose.

## P901 — Replay all five warmup counterexamples

**Progress** — **1/1 engine tasks complete** (T1152). **P0**

- [x] **T1152** *(DONE)* T1151. Check both gates at 819 independently, derive the order of 9 and 11 at 1,274, and verify 2,014 in the final 63 rows including the FP64 input-only replay. Reject a mismatched stage, pair, shape or clear margin. — Both macOS builds passed 30 tests with strict live and crossed exclusions. [T1152](calibration/verification.md#t1152-results).

## P902 — Verify the eager FP16 context witness

**Progress** — **1/1 engine tasks complete** (T1153). **P0**

- [x] **T1153** *(DONE)* T1152. Verify a cancellation example with known FP16 terms, independent FP32 and FP64 results and a changed operand. Recheck context rounding, matched heads, cutoff states and rotary paths without relaxing native equality. — Both macOS builds passed 14 cases, including rejection of a stale FP64 reference. [T1153](calibration/verification.md#t1153-results).

## P903 — Separate native agreement and midpoint stress

**Progress** — **1/1 engine tasks complete** (T1154). **P0**

- [x] **T1154** *(DONE)* T1153. Reproduce equal grouped and batched results as a control. Check unmodified products on their inputs. Replay both adjacent endpoints independently through expert 3, reduction, the shared sum and logits. Do not require an unobserved hardware divergence. — Both macOS builds passed nine tests with equal-kernel and opposing-endpoint replays. [T1154](calibration/verification.md#t1154-results).

## P904 — Reconcile the three routing changes

**Progress** — **1/1 engine tasks complete** (T1155). **P1**

- [x] **T1155** *(DONE)* T1154. Rerun the affected IDs and negative controls on both macOS builds and Linux. Record strict exclusions and remaining gaps relative to the hosted worker. — All 537 IDs passed per environment across the series, including the 53 reruns. Hosted verification of the new branch remains separate. [T1155](calibration/verification.md#t1155-results).

## P905–P908 design and acceptance

[T1118](calibration/verification.md#t1118-results) measured
one packed expert with FP32 scales. At a84d2b2 the regression
suite checks full-width separate projections and the nine
experts with UE8M0 only. For expert 208, directly promoting
the exponent bytes to FP32 changed the first gate entry from
0.0087890625 to 8208. Separately, 1.5 × (1 + 1/256) rounds
to 1.5078125 in BF16 while rounding the scale first gives 1.5.
Check the first case with independently verified synthetic
tiles, the second with a controlled reverse conversion.
Keep header evidence and all public field counts unchanged.

Use the existing CPU conversions, then exercise the official
state-dict loader on a reduced meta model. Verify parameter
contents, order and the exact set of materialized keys.
Keep the comparison of the a84d2b2 CI run with T1151 separate
from the new tests. Preserve strict exclusions.

## P905 — Reconstruct numeric FP32 grids at published width

**Progress** — **1/1 engine tasks complete** (T1156). **P0**

- [x] **T1156** *(DONE)* T1155. Replay decoded FP32 scales for all nine experts, both physical and packed, against the validated UE8M0 products. Reject missing, broadcast, shifted, raw-byte and one-ULP changes. — Both macOS builds matched 396,361,728 products in each representation and rejected grid mutations. [T1156](calibration/verification.md#t1156-results).

## P906 — Verify when the destination rounds

**Progress** — **1/1 engine tasks complete** (T1157). **P0**

- [x] **T1157** *(DONE)* T1156. Use non-power-of-two numeric scales in a reverse-only experiment. Verify the unbound FP32 product and the bound BF16 expert result independently on both forms. Detect an early cast. — Both builds passed all seven cases and distinguished BF16 output rounding from premature scale rounding. [T1157](calibration/verification.md#t1157-results).

## P907 — Load the physical names through Transformers

**Progress** — **1/1 engine tasks complete** (T1158). **P0**

- [x] **T1158** *(DONE)* T1157. Load shuffled synthetic expert keys via the official pre-quantized conversion mapping. Check numeric order across IDs 2 and 10, gate/up ownership, down projection and exact partial load scope. Detect missing or exchanged scale entries. — Both builds passed eight controls. Missing a whole down grid group left an E4M3 parameter despite a clean loader report. [T1158](calibration/verification.md#t1158-results).

## P908 — Reconcile numerical evidence and hosted CI

**Progress** — **1/1 engine tasks complete** (T1159). **P1**

- [x] **T1159** *(DONE)* T1158. Recheck the expert suite on the locked and source builds and offline Linux. Compare the hosted a84d2b2 run with T1151 by ID, record remaining gaps and prioritize reproducible failures. — All 7,710 IDs passed on each macOS build and 161 expert IDs on Linux. Three of the 13 hosted IDs still failed. [T1159](calibration/verification.md#t1159-results).

## P909–P911 design and acceptance

[The a84d2b2 worker](calibration/verification.md#t1159-results)
saw equal second-layer queries after changing MoE channel 46.
On the locked CPU a two-step decrease of the FP16 residual
at that channel left distinct normalized inputs with identical
query projections. Check both actual projections and cache
writes from their own inputs. Preserve exact output replay.

The context check currently applies one test to all changed
coordinates at once. A close midpoint and a different channel
with an FP32 witness can each pass alone and fail together.
Keep the same per-coordinate limits, replay and operand checks.
On failure retain the exact inputs needed to reproduce the
first unexplained product. Do not infer the worker's terms
from a truncated tensor.

## P909 — Replay the second layer after the expert sum

**Progress** — **1/1 engine tasks complete** (T1160). **P0**

- [x] **T1160** *(DONE)* T1159. Recompute query inputs and the three new cache entries from each actual residual. Keep peer slots, earlier state, the three routed edits and final logits checked. Reject a changed latent or cache entry. — All nine expert routing cases passed on both builds, including changed query and cache controls. [T1160](calibration/verification.md#t1160-results).

## P910 — Check attention witnesses by coordinate

**Progress** — **1/1 engine tasks complete** (T1161). **P0**

- [x] **T1161** *(DONE)* T1160. Combine an adjacent midpoint and a separate FP32 product in one check. Require each departure to have its own witness. Reject stale operands, retain strict radius and native equality, and recover exact dot operands from a forced diagnostic. — Both builds passed 15 cases. The 2,049-term diagnostic recovered both operand vectors exactly. [T1161](calibration/verification.md#t1161-results).

## P911 — Recheck the hosted counterexamples

**Progress** — **1/1 engine tasks complete** (T1162). **P1**

- [x] **T1162** *(DONE)* T1161. Run the three remaining IDs, adjacent controls and negative tests on both macOS builds and offline Linux. Identify what still requires a hosted run. — All 24 passed in each of the three CPU environments. The three hosted cases still require a run with these changes. [T1162](calibration/verification.md#t1162-results).

## P912–P916 design and acceptance

At 3a99ab4 both Transformers builds let DeepSeek V3.2's
legacy `num_experts=128` replace `n_routed_experts=256`.
The FP8 inventory accepted all 256 experts. A legacy-only
count was marked as a default. Moving the first sparse
layer from 3 to 4 through `mlp_layer_types` also passed
against unchanged headers. Keep the generic parser open
to supported schedules. Constrain only the FP8 layout
whose dense prefix and appended predictor we can verify.

The T1158 in-memory load also accepted a duplicated scale
grid, FP32 weights, FP64 scales and a one-ULP scale change.
Use the existing conversion and CPU parent checks to connect
raw inputs to destinations at full width. Use synthetic data
only. Preserve the three archive conflicts and all numerical
bounds. The remote run at a84d2b2 predates T1160–T1162.

## P912 — Resolve V3.2 expert count declarations

**Progress** — **1/1 engine tasks complete** (T1163). **P0**

- [x] **T1163** *(DONE)* T1162. Check all three V3.2 count names before normalization and attribute a legacy-only count to its input. Test equal, conflicting, invalid and missing values. Keep V3 and the effective router independent of stale extras. — Both builds passed 370 config and folding tests plus two declaration checks. V3.2 now rejects both alias conflicts and preserves the input source. [T1163](calibration/verification.md#t1163-results).

## P913 — Bind the FP8 inventory to decoder ownership

**Progress** — **1/1 engine tasks complete** (T1164). **P0**

- [x] **T1164** *(DONE)* T1163. Reject a conflicting expert count or an explicit V3.2 MLP schedule inconsistent with the supported physical layout. Check unchanged and mutated headers, reordered layers and the adjacent V3 family. — Both builds passed five cases. The unchanged V3.2 headers now reject swapped layers and a 128-expert override. [T1164](calibration/verification.md#t1164-results).

## P914 — Check the physical FP8 inputs before rounding

**Progress** — **1/1 engine tasks complete** (T1165). **P1**

- [x] **T1165** *(DONE)* T1164. Require the declared E4M3 and FP32 shapes, types and original synthetic multipliers even when all BF16 outputs match. Retain the partial-load and key ownership controls. — Both builds passed ten controls. Four single-key changes left every BF16 destination unchanged and failed the raw checks. [T1165](calibration/verification.md#t1165-results).

## P915 — Replay loaded experts at published width

**Progress** — **1/1 engine tasks complete** (T1166). **P1**

- [x] **T1166** *(DONE)* T1165. Load physical gate, up and down pairs for the exchanged experts through the official mapping. Compare every BF16 entry with the independently reconstructed bank and replay both gate selections through the parent. Detect an exchanged row. — Both builds matched all 88,080,384 BF16 entries, rejected the down swap and replayed both policies in three modes. [T1166](calibration/verification.md#t1166-results).

## P916 — Reconcile offline and hosted evidence

**Progress** — **1/1 engine tasks complete** (T1167). **P1**

- [x] **T1167** *(DONE)* T1166. Rerun the affected configuration, FP8, expert and T1162 routing checks on the locked and source builds. Verify the pinned V3, R1 and V3.2 inventories and record which hosted IDs still need a fresh run. — Both builds passed 1,191 Python and 93 Rust tests. All 138 routing fields reproduced. Three IDs remain unconfirmed on the hosted worker. [T1167](calibration/verification.md#t1167-results).

## P917–P926 design and acceptance

At 6722971 the locked and source builds both accept a V3.2
legacy expert count that fails the raw FP8 inventory. A null
local alias erases a live count. An impossible seven-way
split of 256 experts survives the raw comparison. Swapping
blocks 2 and 3 keeps all 671,877,929,216 parameters and the
same attention schedule. The full model's representative
indices differ at exactly those two positions.

Use existing raw fields, full meta modules and evidence
pointers. Check a folded partition only where the report
establishes it. An unfolded stack alone cannot prove which
blocks have experts. Keep unsupported layouts and missing
evidence explicit. Preserve strict numerical bounds and
avoid protocol changes. Start the hosted comparison first.
T1169–T1177 can proceed independently while it runs.

The T914 matrix has 476 open native cells, 450 about
compute. Of 69 native passes, 57 have only compute gaps
and 43 have six partial claims each. Reproduce both builds
before attributing changes. A product subtotal, header or
synthetic run cannot establish a complete kernel cost or
released weight values.

## P917 — Recheck the hosted numerical cases

**Progress** — **1/1 engine tasks complete** (T1168). **P0**

- [x] **T1168** *(DONE)* T1167. Check the new main CI SHA, Python and Rust results against the three failing IDs at a84d2b2. Reconstruct residual failures from recorded inputs when available. Keep passing, perturbed and missing evidence controls. — Rust passed. Python had two remaining failures. Both were reconstructed from the recorded operands. [T1168](calibration/verification.md#t1168-results).

## P918 — Align DeepSeek expert declarations

**Progress** — **1/1 engine tasks complete** (T1169). **P0**

- [x] **T1169** *(DONE)* T1167. Check legacy-only and local-only declarations through model loading, raw comparisons, physical headers and stacked banks. Reject destructive nulls and conflicts, preserve the V3 legacy exception and retain raw provenance. — Eleven cases passed per build, including four equivalent layouts across three pinned releases. [T1169](calibration/verification.md#t1169-results).

## P919 — Verify folded MoE ownership without headers

**Progress** — **1/1 engine tasks complete** (T1170). **P0**

- [x] **T1170** *(DONE)* T1169. Compare V3.2 MLP positions to the reported partition and original full modules in ordinary verification. Detect a count-preserving swap. Exercise valid non-prefix, unfolded and missing evidence cases without inferring MLP type from attention. — Both direct comparisons located indices 2 and 3 at fixed total size. Each build passed 612 verification tests. [T1170](calibration/verification.md#t1170-results).

## P920 — Enforce routing capacity

**Progress** — **1/1 engine tasks complete** (T1171). **P0**

- [x] **T1171** *(DONE)* T1170. Reuse the effective group constraints for available DeepSeek V3 and V3.2 routing inputs. Check malformed groups, minimum group size, selected capacity, dense-only and missing inputs. Preserve independent storage and V2 behavior. — Both builds passed 55 cases and rejected 18 invalid edits each across the three pinned configurations. [T1171](calibration/verification.md#t1171-results).

## P921 — Reconcile public fields

**Progress** — **1/1 engine tasks complete** (T1172). **P1**

- [x] **T1172** *(DONE)* T1171. Replay all 69 native cases against T914 on both builds. Compare by revision, component, field and profile. Account for any changed cells and test a changed reference. — All 5,995 cells matched on both builds. Source lines alone explain 22 changed decode hashes per build. [T1172](calibration/verification.md#t1172-results).

## P922 — Identify the remaining arithmetic evidence

**Progress** — **1/1 engine tasks complete** (T1173). **P1**

- [x] **T1173** *(DONE)* T1172. Reconcile the 414 partial claims by mode and operator coverage. Distinguish independently reproduced products, explicit scalar work, conditional bounds and omitted costs. — All 414 scoped subtotals reproduced on each build. Both builds rejected 828 single-cell edits and omissions. [T1173](calibration/verification.md#t1173-results).

## P923 — Audit opaque operators

**Progress** — **1/1 engine tasks complete** (T1174). **P1**

- [x] **T1174** *(DONE)* T1173. Check the 36 opaque profiles by operator, input shape, selection count and layer expansion. Test missing or altered evidence. Keep kernel arithmetic unknown where only logical work is visible. — Both builds rejected all 210 mutations across 70 calls and recovered all 36 opaque profiles. [T1174](calibration/verification.md#t1174-results).

## P924 — Qualify the closest native releases

**Progress** — **1/1 engine tasks complete** (T1175). **P1**

- [x] **T1175** *(DONE)* T1174. Isolate the 43 six-gap releases by identity. Check both modes against the independently measured subtotals and document residual blockers on a dense decoder. Reject missing profiles and unsupported completeness claims. — Each build matched 258 subtotals across 43 releases and rejected 86 omissions and 258 false completeness claims. [T1175](calibration/verification.md#t1175-results).

## P925 — Reproduce the six disputed fields

**Progress** — **1/1 engine tasks complete** (T1176). **P1**

- [x] **T1176** *(DONE)* T1172. Compare RWKV batch-one and batched decode, SmolLM declared and stored types, and the three DeepSeek index totals versus tensor spans. Preserve the observed verdicts unless the source evidence changes. — Both builds reproduced three mismatches and three conflicts from full-model decode and tensor headers. [T1176](calibration/verification.md#t1176-results).

## P926 — Reassess non-native coverage

**Progress** — **1/1 engine tasks complete** (T1177). **P2**

- [x] **T1177** *(DONE)* T1172. Recheck the six accessible releases without a native pass against local mappings, pinned artifacts and alternative checks. Record the smallest missing evidence per release, separating the access-gated entry and synthetic controls. — Six native blockers remain. Each build passed 72 targeted alternative checks with one gated release excluded. [T1177](calibration/verification.md#t1177-results).

## P927 — Require an observed folded trace

**Progress** — **1/1 engine tasks complete** (T1178). **P0**

At 5459319 both builds still report a matching V3.2 MLP
partition with an empty trace list. Strict evaluation rejects
the report separately for missing traces. A conflict on the
folding flag also becomes unknown in the field result.
Check for a trace before interpreting its representatives.
Preserve explicit folding conflicts in the shared comparison.
Keep the existing strict report check and the protocol unchanged.

- [x] **T1178** *(DONE)* T1170. Require the raw and full-model partition checks to agree on empty traces, conflicting flags, absent evidence and a valid folded graph. Run both versions and the neighboring verifier tests. — Both builds agreed on six pinned controls and passed 614 verifier tests each. [T1178](calibration/verification.md#t1178-results).

## P928 — Replay an independent FP32 reduction

**Progress** — **1/1 engine tasks complete** (T1179). **P0**

T1168 reproduced both hosted failures. For a still unexplained
adjacent FP16 value inside the existing radius, independently
multiply the same operands in FP32. Accumulate indices modulo
four in order and combine the four sums in a balanced tree.
Require the additional product to lie within the existing
radius of the FP64 result and round to the observed value.
Retain native replay, the exact local FP64 reference and every
original limit. Fix this one order in advance of future runs.
An arithmetic witness does not identify kernel internals.

- [x] **T1179** *(DONE)* T1168. Preserve both synthetic hosted vectors and recheck them on both builds. Test missing and stale evidence, an unwitnessed adjacent value, excess error and a changed output. Recheck the original three test IDs and their numerical controls. — Both hosted vectors now pass offline. Both builds passed 27 controls. Hosted rerun pending a future push. [T1179](calibration/verification.md#t1179-results).
