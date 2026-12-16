% @title WordNet Lexical Generator
% @description WordNet lexical relation generator for pretraining, QA/cloze benchmarks, and binary/multiclass probing (uses SWI-Prolog pack wordnet / library(wn) with WNprolog-3.0, or a compact English fallback graph).
% @entry generate
% @pack wordnet  source=wordnet  library=wn  doc="SWI-Prolog WordNet pack (install via pack_install(wordnet))"
% @env  WNDB     default=/usr/local/WordNet-3.0  asset_subdir=wordnet  file=wn_s.pl  doc="WordNet 3.0 Prolog DB folder (WNprolog-3.0.tar.gz containing wn_s.pl); can point to $MATFORMER_ASSETS/wordnet without root"
% @var  option     kind=radio  default=as_pretrain  options=as_pretrain,as_benchmark,as_probing              label="Output mode"       doc="Pretraining sentences, QA/cloze/yes-no benchmarks, or finetuning/probing pairs."
% @var  tasks      kind=multi  default=gloss,hypernym,synonym,antonym,part  options=gloss,hypernym,synonym,antonym,part  label="Lexical relations" doc="WordNet relation families to sample from."
% @var  eval_task  kind=choice default=qa           options=qa,cloze,yes_no,binary_probe,multiclass_probe    label="Benchmark / probe" doc="Format for as_benchmark / as_probing (binary_probe: 1/0 pair; multiclass_probe: 0..5 class id)."
% @var  pair_sep   kind=text   default=" [SEP] "                                                             label="Pair separator"    doc="Separator between the two items in probing/finetuning pairs."
% @var  lang       kind=choice default=en           options=en,it,fr,es,de                                   label="Language"          doc="Sentence/prompt language (fallback mini-lexicon stays English)."

:- use_module(library(random)).

:- if((
    exists_source(library(wn)),
    ( getenv('WNDB', WNDir) -> true ; WNDir = '/usr/local/WordNet-3.0' ),
    atomic_list_concat([WNDir, '/wn_s.pl'], WNSFile),
    exists_file(WNSFile)
)).
:- use_module(library(wn)).
using_fallback(false).
:- else.
using_fallback(true).
:- initialization(
    format(user_error,
           'WARNING: examples/wordnet.pl is using the built-in English fallback mini-lexicon (SWI-Prolog pack wordnet / library(wn) or WNprolog wn_s.pl in WNDB not found).~n',
           [])
).
% Compact English fallback WordNet facts (wn_s/6, wn_g/2, wn_hyp/2, wn_ant/4, wn_mp/2)
wn_s(100, 1, dog, n, 1, 0).
wn_s(100, 2, domestic_dog, n, 1, 0).
wn_s(101, 1, mammal, n, 1, 0).
wn_s(102, 1, cat, n, 1, 0).
wn_s(102, 2, feline, n, 1, 0).
wn_s(103, 1, oak, n, 1, 0).
wn_s(104, 1, tree, n, 1, 0).
wn_s(105, 1, car, n, 1, 0).
wn_s(105, 2, automobile, n, 1, 0).
wn_s(106, 1, vehicle, n, 1, 0).
wn_s(107, 1, wheel, n, 1, 0).
wn_s(108, 1, branch, n, 1, 0).
wn_s(200, 1, hot, a, 1, 0).
wn_s(201, 1, cold, a, 1, 0).
wn_s(202, 1, fast, a, 1, 0).
wn_s(202, 2, quick, a, 1, 0).
wn_s(203, 1, slow, a, 1, 0).

wn_g(100, 'a domesticated carnivorous mammal kept as a pet').
wn_g(102, 'a small domesticated carnivorous mammal with soft fur').
wn_g(103, 'a deciduous tree bearing acorns').
wn_g(105, 'a four-wheeled road vehicle powered by an engine').
wn_g(200, 'having a high degree of heat or temperature').
wn_g(202, 'moving or capable of moving at high speed').

wn_hyp(100, 101).
wn_hyp(102, 101).
wn_hyp(103, 104).
wn_hyp(105, 106).

wn_ant(200, 1, 201, 1).
wn_ant(202, 1, 203, 1).

wn_mp(105, 107).
wn_mp(104, 108).
:- endif.

% ---------- multi-language templates (add a language by adding clauses below) ----------

% Pretraining statements
tpl(en, pt_gloss,    '~w: ~w').
tpl(it, pt_gloss,    '~w: ~w').
tpl(fr, pt_gloss,    '~w : ~w').
tpl(es, pt_gloss,    '~w: ~w').
tpl(de, pt_gloss,    '~w: ~w').

tpl(en, pt_hypernym, 'A ~w is a kind of ~w.').
tpl(it, pt_hypernym, 'Un ~w è un tipo di ~w.').
tpl(fr, pt_hypernym, 'Un ~w est une sorte de ~w.').
tpl(es, pt_hypernym, 'Un ~w es un tipo de ~w.').
tpl(de, pt_hypernym, 'Ein ~w ist eine Art von ~w.').

tpl(en, pt_synonym,  '~w and ~w are synonyms.').
tpl(it, pt_synonym,  '~w e ~w sono sinonimi.').
tpl(fr, pt_synonym,  '~w et ~w sont synonymes.').
tpl(es, pt_synonym,  '~w y ~w son sinónimos.').
tpl(de, pt_synonym,  '~w und ~w sind Synonyme.').

tpl(en, pt_antonym,  '~w is an antonym of ~w.').
tpl(it, pt_antonym,  '~w è un contrario di ~w.').
tpl(fr, pt_antonym,  '~w est un antonyme de ~w.').
tpl(es, pt_antonym,  '~w es un antónimo de ~w.').
tpl(de, pt_antonym,  '~w ist ein Antonym von ~w.').

tpl(en, pt_part,     'A ~w has a ~w as a part.').
tpl(it, pt_part,     'Un ~w ha ~w come parte.').
tpl(fr, pt_part,     'Un ~w a ~w comme partie.').
tpl(es, pt_part,     'Un ~w tiene ~w como parte.').
tpl(de, pt_part,     'Ein ~w hat ~w als Teil.').

% Cloze prompts
tpl(en, cl_hypernym, 'A ~w is a kind of ____.').
tpl(it, cl_hypernym, 'Un ~w è un tipo di ____.').
tpl(fr, cl_hypernym, 'Un ~w est une sorte de ____.').
tpl(es, cl_hypernym, 'Un ~w es un tipo de ____.').
tpl(de, cl_hypernym, 'Ein ~w ist eine Art von ____.').

tpl(en, cl_antonym,  'The opposite of ~w is ____.').
tpl(it, cl_antonym,  'Il contrario di ~w è ____.').
tpl(fr, cl_antonym,  'Le contraire de ~w est ____.').
tpl(es, cl_antonym,  'El opuesto de ~w es ____.').
tpl(de, cl_antonym,  'Das Gegenteil von ~w ist ____.').

tpl(en, cl_part,     'A ~w has a ____ as a part.').
tpl(it, cl_part,     'Un ~w ha ____ come parte.').
tpl(fr, cl_part,     'Un ~w a ____ comme partie.').
tpl(es, cl_part,     'Un ~w tiene ____ como parte.').
tpl(de, cl_part,     'Ein ~w hat ____ als Teil.').

tpl(en, cl_synonym,  'A synonym of ~w is ____.').
tpl(it, cl_synonym,  'Un sinonimo di ~w è ____.').
tpl(fr, cl_synonym,  'Un synonyme de ~w est ____.').
tpl(es, cl_synonym,  'Un sinónimo de ~w es ____.').
tpl(de, cl_synonym,  'Ein Synonym von ~w ist ____.').

tpl(en, cl_gloss,    '____ means: ~w').
tpl(it, cl_gloss,    '____ significa: ~w').
tpl(fr, cl_gloss,    '____ signifie : ~w').
tpl(es, cl_gloss,    '____ significa: ~w').
tpl(de, cl_gloss,    '____ bedeutet: ~w').

% QA prompts
tpl(en, qa_gloss,    'What is the definition of ~w?').
tpl(it, qa_gloss,    'Qual è la definizione di ~w?').
tpl(fr, qa_gloss,    'Quelle est la définition de ~w ?').
tpl(es, qa_gloss,    '¿Cuál es la definición de ~w?').
tpl(de, qa_gloss,    'Was ist die Definition von ~w?').

tpl(en, qa_hypernym, 'What kind of thing is a ~w?').
tpl(it, qa_hypernym, 'Che tipo di cosa è un ~w?').
tpl(fr, qa_hypernym, 'Quel genre de chose est un ~w ?').
tpl(es, qa_hypernym, '¿Qué tipo de cosa es un ~w?').
tpl(de, qa_hypernym, 'Was für eine Art Ding ist ein ~w?').

tpl(en, qa_synonym,  'Give a synonym for ~w.').
tpl(it, qa_synonym,  'Indica un sinonimo di ~w.').
tpl(fr, qa_synonym,  'Donnez un synonyme de ~w.').
tpl(es, qa_synonym,  'Indica un sinónimo de ~w.').
tpl(de, qa_synonym,  'Nenne ein Synonym für ~w.').

tpl(en, qa_antonym,  'What is an antonym of ~w?').
tpl(it, qa_antonym,  'Qual è un contrario di ~w?').
tpl(fr, qa_antonym,  'Quel est un antonyme de ~w ?').
tpl(es, qa_antonym,  '¿Cuál es un antónimo de ~w?').
tpl(de, qa_antonym,  'Was ist ein Antonym von ~w?').

tpl(en, qa_part,     'Name a part of a ~w.').
tpl(it, qa_part,     'Indica una parte di un ~w.').
tpl(fr, qa_part,     'Nommez une partie d''un ~w.').
tpl(es, qa_part,     'Nombra una parte de un ~w.').
tpl(de, qa_part,     'Nenne einen Teil eines ~w.').

% Yes/No wrapper & labels
tpl(en, yes_no_q, 'True or false: ~w').
tpl(it, yes_no_q, 'Vero o falso: ~w').
tpl(fr, yes_no_q, 'Vrai ou faux : ~w').
tpl(es, yes_no_q, 'Verdadero o falso: ~w').
tpl(de, yes_no_q, 'Wahr oder falsch: ~w').

tpl(en, yes, "yes").  tpl(en, no, "no").
tpl(it, yes, "sì").   tpl(it, no, "no").
tpl(fr, yes, "oui").  tpl(fr, no, "non").
tpl(es, yes, "sí").   tpl(es, no, "no").
tpl(de, yes, "ja").   tpl(de, no, "nein").

get_tpl(Lang, Key, Val) :-
    ( tpl(Lang, Key, V) -> Val = V ; tpl(en, Key, Val) ).

% ---------- helpers ----------

cfg(Key, Default, Val) :-
    ( mf_var(Key, V) -> Val = V ; Val = Default ).

to_atom(V, A) :-
    ( atom(V) -> A = V ; atom_string(A, V) ).

lemma_text(Atom, Text) :-
    ( sub_atom(Atom, _, 1, _, '_') ->
        atom_string(Atom, S),
        split_string(S, "_", "", Parts),
        maplist(atom_string, Atoms, Parts),
        atomic_list_concat(Atoms, ' ', Text)
    ; Text = Atom
    ).

first_lemma(Synset, Text) :-
    once(wn_s(Synset, _, A, _, _, _)),
    lemma_text(A, Text).

% ---------- lexical relations (O(1) cached integer indices for full WordNet speed) ----------

:- dynamic user:mf_wn_len/3.
:- dynamic user:mf_wn_item/4.

wn_mode(Mode) :-
    ( using_fallback(true) -> Mode = fallback ; Mode = real ).

wn_first_lemma(Synset, Text) :-
    once(wn_s(Synset, _, A, _, _, _)),
    lemma_text(A, Text).

% Build O(1) JIT-indexed facts user:mf_wn_item(Mode, Task, Idx, Elem) ONCE per (Mode, Task).
% Using per-element indexed facts (rather than storing a 100k-element compound term in assertz)
% avoids copying the whole array on every lookup — giving true O(1) ~10us sampling!
assert_indexed([], _, _, _).
assert_indexed([H|T], Mode, Task, I) :-
    assertz(user:mf_wn_item(Mode, Task, I, H)),
    I1 is I + 1,
    assert_indexed(T, Mode, Task, I1).

ensure_index(Task, Mode, Len) :-
    wn_mode(Mode),
    ( user:mf_wn_len(Mode, Task, Len) -> true
    ; ( Task == gloss    -> findall(S, wn_g(S, _), Raw)
      ; Task == hypernym -> findall(S-H, wn_hyp(S, H), Raw)
      ; Task == synonym  -> findall(S, wn_s(S, 2, _, _, _, _), Raw)
      ; Task == antonym  -> findall(ant(S1, N1, S2, N2), wn_ant(S1, N1, S2, N2), Raw)
      ; Task == part     -> findall(W-P, wn_mp(W, P), Raw)
      ; Task == synsets  -> findall(S, wn_s(S, 1, _, _, _, _), Raw)
      ),
      length(Raw, Len),
      assert_indexed(Raw, Mode, Task, 1),
      assertz(user:mf_wn_len(Mode, Task, Len))
    ).

pick_random(Task, Elem) :-
    ensure_index(Task, Mode, Len),
    Len > 0,
    random_between(1, Len, Idx),
    user:mf_wn_item(Mode, Task, Idx, Elem), !.

sample_relation(gloss, S, Word, Gloss) :- !,
    pick_random(gloss, S),
    wn_first_lemma(S, Word),
    wn_g(S, Gloss).

sample_relation(hypernym, S, Word, Hyper) :- !,
    pick_random(hypernym, S-H),
    wn_first_lemma(S, Word),
    wn_first_lemma(H, Hyper).

sample_relation(synonym, S, A, B) :- !,
    pick_random(synonym, S),
    findall(Atom, wn_s(S, _, Atom, _, _, _), Atoms0),
    sort(Atoms0, Atoms),
    Atoms = [A1, A2 | _],
    ( Atoms = [_, _] ->
        lemma_text(A1, A), lemma_text(A2, B)
    ; random_member(Pick1, Atoms),
      exclude(==(Pick1), Atoms, Rest),
      random_member(Pick2, Rest),
      lemma_text(Pick1, A), lemma_text(Pick2, B)
    ).

sample_relation(antonym, S1, Word, Opp) :- !,
    pick_random(antonym, ant(S1, N1, S2, N2)),
    wn_s(S1, N1, A1, _, _, _),
    wn_s(S2, N2, A2, _, _, _),
    lemma_text(A1, Word),
    lemma_text(A2, Opp).

sample_relation(part, W, Whole, Part) :- !,
    pick_random(part, W-P),
    wn_first_lemma(W, Whole),
    wn_first_lemma(P, Part).

% O(1) first-argument-indexed synset relation check (avoids scanning 206k+ wn_s/6 facts)
rel_holds_syn(gloss, S1, S2)    :- S1 == S2, !.
rel_holds_syn(synonym, S1, S2)  :- S1 == S2, !.
rel_holds_syn(hypernym, S1, S2) :- ( S1 == S2 ; wn_hyp(S1, S2) ), !.
rel_holds_syn(antonym, S1, S2)  :- ( S1 == S2 ; wn_ant(S1, _, S2, _) ; wn_ant(S2, _, S1, _) ), !.
rel_holds_syn(part, S1, S2)     :- ( S1 == S2 ; wn_mp(S1, S2) ), !.

sample_distractor_candidate(gloss, S, Cand) :- !,
    pick_random(gloss, S),
    wn_g(S, Cand).
sample_distractor_candidate(hypernym, H, Cand) :- !,
    pick_random(hypernym, _-H),
    wn_first_lemma(H, Cand).
sample_distractor_candidate(antonym, S2, Cand) :- !,
    pick_random(antonym, ant(_, _, S2, N2)),
    wn_s(S2, N2, A2, _, _, _),
    lemma_text(A2, Cand).
sample_distractor_candidate(part, P, Cand) :- !,
    pick_random(part, _-P),
    wn_first_lemma(P, Cand).
sample_distractor_candidate(_, S, Cand) :-
    pick_random(synsets, S),
    wn_first_lemma(S, Cand).

random_distractor(Task, S1, Anchor, Exclude, Other) :-
    ( pick_non_related(16, Task, S1, Anchor, Exclude, Cand) -> Other = Cand
    ; Other = unknown
    ).

pick_non_related(N, Task, S1, Anchor, Exclude, Cand) :-
    N > 0,
    sample_distractor_candidate(Task, S2, Try),
    ( Try \== Exclude, Try \== Anchor, \+ rel_holds_syn(Task, S1, S2) ->
        Cand = Try
    ; N1 is N - 1,
      pick_non_related(N1, Task, S1, Anchor, Exclude, Cand)
    ).

% Relation class IDs for multi-class probing/finetuning
relation_class(unrelated, 0).
relation_class(synonym,   1).
relation_class(antonym,   2).
relation_class(hypernym,  3).
relation_class(part,      4).
relation_class(gloss,     5).

% ---------- rendering ----------

task_key(Prefix, Task, Key) :-
    atom_concat(Prefix, Task, Key).

pretrain_text(Lang, Task, X, Y, Out) :-
    task_key(pt_, Task, Key),
    get_tpl(Lang, Key, Fmt),
    format(string(Out), Fmt, [X, Y]).

pair_text(Sep, A, B, Out) :-
    format(string(Out), '~w~w~w', [A, Sep, B]).

probe_item(multiclass_probe, Sep, Task, S1, A, B, Out) :- !,
    random_member(IsPos, [true, true, false]),
    ( IsPos == true ->
        Shown = B,
        relation_class(Task, Label),
        atom_string(Task, LabelName)
    ; random_distractor(Task, S1, A, B, Shown),
      Label = 0,
      LabelName = "unrelated"
    ),
    pair_text(Sep, A, Shown, Text),
    format(string(WA), '~w', [A]),
    format(string(WB), '~w', [Shown]),
    Out = _{text: Text, label: Label, label_name: LabelName, word_a: WA, word_b: WB, task: "multiclass_probe"}.

probe_item(_, Sep, Task, S1, A, B, Out) :-
    random_member(IsPos, [true, false]),
    ( IsPos == true -> Shown = B, Label = 1
    ; random_distractor(Task, S1, A, B, Shown), Label = 0
    ),
    pair_text(Sep, A, Shown, Text),
    format(string(WA), '~w', [A]),
    format(string(WB), '~w', [Shown]),
    atom_string(Task, RelStr),
    Out = _{text: Text, label: Label, relation: RelStr, word_a: WA, word_b: WB, task: "binary_probe"}.

bench_item(cloze, Lang, gloss, _, W, G, Q, A) :- !,
    get_tpl(Lang, cl_gloss, Fmt),
    format(string(Q), Fmt, [G]),
    format(string(A), '~w', [W]).
bench_item(cloze, Lang, Task, _, X, Y, Q, A) :- !,
    task_key(cl_, Task, Key),
    get_tpl(Lang, Key, Fmt),
    format(string(Q), Fmt, [X]),
    format(string(A), '~w', [Y]).

bench_item(yes_no, Lang, Task, S1, X, Y, Q, Label) :- !,
    random_member(IsTrue, [true, false]),
    ( IsTrue == true -> Shown = Y, get_tpl(Lang, yes, Label)
    ; random_distractor(Task, S1, X, Y, Shown), get_tpl(Lang, no, Label)
    ),
    pretrain_text(Lang, Task, X, Shown, Stmt),
    get_tpl(Lang, yes_no_q, Fmt),
    format(string(Q), Fmt, [Stmt]).

bench_item(_, Lang, Task, _, X, Y, Q, A) :-
    task_key(qa_, Task, Key),
    get_tpl(Lang, Key, Fmt),
    format(string(Q), Fmt, [X]),
    format(string(A), '~w', [Y]).

% ---------- entry point ----------

generate(Out) :-
    cfg(tasks, [gloss, hypernym, synonym, antonym, part], TasksRaw),
    cfg(option, as_pretrain, OptRaw),
    cfg(eval_task, qa, EvalRaw),
    cfg(pair_sep, " [SEP] ", Sep),
    cfg(lang, en, LangRaw),
    to_atom(OptRaw, Option),
    to_atom(EvalRaw, EvalTask),
    to_atom(LangRaw, Lang),
    random_member(TaskRaw, TasksRaw),
    to_atom(TaskRaw, Task),
    sample_relation(Task, S1, A, B),
    ( Option == as_pretrain ->
        pretrain_text(Lang, Task, A, B, Out)
    ; ( Option == as_probing ; EvalTask == binary_probe ; EvalTask == multiclass_probe ) ->
        probe_item(EvalTask, Sep, Task, S1, A, B, Out)
    ; bench_item(EvalTask, Lang, Task, S1, A, B, Prompt, Label),
      atom_string(Task, TaskStr),
      Out = _{text: Prompt, label: Label, task: TaskStr}
    ).
