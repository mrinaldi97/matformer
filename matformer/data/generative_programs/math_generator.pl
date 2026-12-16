% @title Math Generator
% @description Synthetic arithmetic & modular-addition generator for pretraining, benchmarks, and grokking / interpretability studies.
% @entry generate
% @var option     kind=radio  default=as_pretrain  options=as_pretrain,as_benchmark                                          label="Output mode"     doc="Full pretraining strings or structured prompt+label benchmarks."
% @var eval_task  kind=choice default=regression   options=regression,yes_no,qa                                              label="Benchmark task"  doc="Label format used when Output mode is as_benchmark."
% @var lang       kind=choice default=en           options=en,it,fr,es,de                                                    label="Language"        doc="Prompt template language (en, it, fr, es, de)."
% @var field      kind=radio  default=N            options=N,Z,Q,R,C                                                         label="Number field"    doc="N (natural), Z (integer), Q (rational), R (real), C (complex)."
% @var tasks      kind=multi  default=sum,subtraction,multiplication,division  options=sum,subtraction,multiplication,division,modular_addition  label="Tasks" doc="Operations sampled uniformly."
% @var digits        kind=slider default=2            min=1 max=6 step=1                                                        label="Operand digits"  doc="Max decimal digits for standard field operations."
% @var modulus       kind=int    default=97           min=2 max=10000                                                           label="Modulus (mod p)" doc="Modulus p used by modular_addition (e.g. 97 or 113 for grokking)."
% @var prompt_prefix kind=text   default=auto                                                                                   label="Prompt prefix"   doc="'auto' uses the language template, 'none' outputs bare '2 + 2 = 4', or type any custom prefix (e.g. 'Calculate:')."

:- use_module(library(random)).
:- discontiguous sample_and_eval/7.

% ---------- config helpers ----------

cfg(Key, Default, Val) :-
    ( mf_var(Key, V) -> Val = V ; Val = Default ).

to_atom(V, A) :-
    ( atom(V) -> A = V ; atom_string(A, V) ).

norm_task(Raw, Task) :-
    to_atom(Raw, A),
    ( A == substraction -> Task = subtraction
    ; A == mod_add      -> Task = modular_addition
    ; Task = A
    ).

op_symbol(sum, '+').
op_symbol(subtraction, '-').
op_symbol(multiplication, '*').
op_symbol(division, '/').

% ---------- multi-language prompt templates (add a language by adding clauses below) ----------

tpl(en, compute, 'Compute: ~w =').
tpl(it, compute, 'Calcola: ~w =').
tpl(fr, compute, 'Calculez : ~w =').
tpl(es, compute, 'Calcula: ~w =').
tpl(de, compute, 'Berechne: ~w =').

tpl(en, is_eq, 'Is ~w = ~w?').
tpl(it, is_eq, 'È vero che ~w = ~w?').
tpl(fr, is_eq, 'Est-ce que ~w = ~w ?').
tpl(es, is_eq, '¿Es ~w = ~w?').
tpl(de, is_eq, 'Ist ~w = ~w?').

tpl(en, what_is, 'What is ~w?').
tpl(it, what_is, 'Quanto fa ~w?').
tpl(fr, what_is, 'Combien fait ~w ?').
tpl(es, what_is, '¿Cuánto es ~w?').
tpl(de, what_is, 'Was ist ~w?').

tpl(en, yes, "yes").  tpl(en, no, "no").
tpl(it, yes, "sì").   tpl(it, no, "no").
tpl(fr, yes, "oui").  tpl(fr, no, "non").
tpl(es, yes, "sí").   tpl(es, no, "no").
tpl(de, yes, "ja").   tpl(de, no, "nein").

get_tpl(Lang, Key, Val) :-
    ( tpl(Lang, Key, V) -> Val = V ; tpl(en, Key, Val) ).

% ---------- number sampling & arithmetic per field ----------

max_val(Digits, Max) :-
    Max is 10 ** max(1, Digits) - 1.

rand_nonzero(Lo, Hi, V) :-
    repeat,
    random_between(Lo, Hi, V),
    V =\= 0, !.

% Natural numbers (N): closed under all 4 operations (exact division, non-negative diff)
sample_and_eval('N', Task, Digits, SA, SB, AnsStr, AnsNum) :-
    max_val(Digits, Max),
    ( Task == sum ->
        random_between(0, Max, A), random_between(0, Max, B), R is A + B
    ; Task == subtraction ->
        random_between(0, Max, X), random_between(0, Max, Y),
        A is max(X, Y), B is min(X, Y), R is A - B
    ; Task == multiplication ->
        random_between(0, Max, A), random_between(0, Max, B), R is A * B
    ; Task == division ->
        QMax is max(1, Max // 2),
        random_between(1, Max, B), random_between(0, QMax, R), A is B * R
    ),
    format(string(SA), '~w', [A]),
    format(string(SB), '~w', [B]),
    format(string(AnsStr), '~w', [R]),
    AnsNum = R.

% Integers (Z): signed integers, exact integer division
sample_and_eval('Z', Task, Digits, SA, SB, AnsStr, AnsNum) :-
    max_val(Digits, Max), Neg is -Max,
    ( Task == sum ->
        random_between(Neg, Max, A), random_between(Neg, Max, B), R is A + B
    ; Task == subtraction ->
        random_between(Neg, Max, A), random_between(Neg, Max, B), R is A - B
    ; Task == multiplication ->
        random_between(Neg, Max, A), random_between(Neg, Max, B), R is A * B
    ; Task == division ->
        rand_nonzero(Neg, Max, B),
        QMax is max(1, Max // 2), QNeg is -QMax,
        random_between(QNeg, QMax, R), A is B * R
    ),
    format_signed(A, SA),
    format_signed(B, SB),
    format(string(AnsStr), '~w', [R]),
    AnsNum = R.

format_signed(N, S) :-
    ( N < 0 -> format(string(S), '(~w)', [N]) ; format(string(S), '~w', [N]) ).

% Rationals (Q): exact p/q via SWI-Prolog rational numbers
rand_rat(Digits, NonZero, Q) :-
    max_val(Digits, Max), Neg is -Max,
    DMax is max(2, min(Max, 20)),
    ( NonZero == true -> rand_nonzero(Neg, Max, Num) ; random_between(Neg, Max, Num) ),
    random_between(1, DMax, Den),
    Q is Num rdiv Den.

fmt_rat(Q, S) :-
    rational(Q, N, D),
    ( D =:= 1 -> format(string(S), '~w', [N]) ; format(string(S), '~w/~w', [N, D]) ).

sample_and_eval('Q', Task, Digits, SA, SB, AnsStr, AnsNum) :-
    rand_rat(Digits, false, A),
    ( Task == division -> rand_rat(Digits, true, B) ; rand_rat(Digits, false, B) ),
    ( Task == sum            -> R is A + B
    ; Task == subtraction    -> R is A - B
    ; Task == multiplication -> R is A * B
    ; Task == division       -> R is A / B
    ),
    fmt_rat(A, SA), fmt_rat(B, SB), fmt_rat(R, AnsStr),
    AnsNum is float(R).

% Reals (R): rounded decimals
rand_real(Digits, NonZero, V) :-
    max_val(Digits, Max), Neg is -Max,
    ( NonZero == true -> rand_nonzero(Neg, Max, I) ; random_between(Neg, Max, I) ),
    random_between(0, 99, Frac),
    ( I < 0 -> Sign = -1 ; Sign = 1 ),
    V0 is I + Sign * (Frac / 100.0),
    V is round(V0 * 100) / 100.0.

sample_and_eval('R', Task, Digits, SA, SB, AnsStr, AnsNum) :-
    rand_real(Digits, false, A),
    ( Task == division -> rand_real(Digits, true, B) ; rand_real(Digits, false, B) ),
    ( Task == sum            -> R0 is A + B
    ; Task == subtraction    -> R0 is A - B
    ; Task == multiplication -> R0 is A * B
    ; Task == division       -> R0 is A / B
    ),
    R is round(R0 * 10000) / 10000.0,
    format(string(SA), '~2f', [A]),
    format(string(SB), '~2f', [B]),
    format(string(AnsStr), '~4g', [R]),
    AnsNum = R.

% Complex numbers (C): a + bi
rand_complex(Digits, NonZero, c(Re, Im)) :-
    max_val(Digits, Max), Neg is -Max,
    repeat,
    random_between(Neg, Max, Re),
    random_between(Neg, Max, Im),
    ( NonZero == true -> (Re =\= 0 ; Im =\= 0) ; true ), !.

fmt_complex(c(Re, Im), S) :-
    ( Im >= 0 -> format(string(S), '(~w + ~wi)', [Re, Im])
    ; AbsIm is -Im, format(string(S), '(~w - ~wi)', [Re, AbsIm])
    ).

sample_and_eval('C', Task, Digits, SA, SB, AnsStr, AnsStr) :-
    rand_complex(Digits, false, c(A, B)),
    ( Task == division -> rand_complex(Digits, true, c(C, D)) ; rand_complex(Digits, false, c(C, D)) ),
    ( Task == sum ->
        Re is A + C, Im is B + D
    ; Task == subtraction ->
        Re is A - C, Im is B - D
    ; Task == multiplication ->
        Re is A * C - B * D, Im is A * D + B * C
    ; Task == division ->
        Den is C * C + D * D,
        Re is round(((A * C + B * D) / Den) * 100) / 100.0,
        Im is round(((B * C - A * D) / Den) * 100) / 100.0
    ),
    fmt_complex(c(A, B), SA),
    fmt_complex(c(C, D), SB),
    fmt_complex(c(Re, Im), AnsStr).

% ---------- modular addition (Z / pZ, grokking / interpretability) ----------

sample_mod_add(Mod, Expr, AnsStr, R, A, B) :-
    P is max(2, Mod),
    Hi is P - 1,
    random_between(0, Hi, A),
    random_between(0, Hi, B),
    R is (A + B) mod P,
    format(string(Expr), '~w + ~w mod ~w', [A, B, P]),
    format(string(AnsStr), '~w', [R]).

% ---------- perturbation for yes/no benchmarks ----------

perturb_mod(R, Mod, WrongStr) :-
    P is max(2, Mod),
    Hi is P - 1,
    random_between(1, Hi, Shift),
    W is (R + Shift) mod P,
    format(string(WrongStr), '~w', [W]).

perturb_answer('C', AnsStr, Wrong) :- !,
    random_between(1, 5, Shift),
    format(string(Wrong), '~w + ~w', [AnsStr, Shift]).
perturb_answer('Q', _, Wrong) :- !,
    random_between(1, 9, N), random_between(2, 9, D),
    format(string(Wrong), '~w/~w', [N, D]).
perturb_answer(_, AnsNum, WrongStr) :-
    random_member(Delta, [-3, -2, -1, 1, 2, 3]),
    W is AnsNum + Delta,
    format(string(WrongStr), '~w', [W]).

% ---------- prompt rendering (supports auto template, bare 'none', or custom prefix) ----------

is_none_prefix(P) :-
    ( P == "" ; P == '' ; P == none ; P == "none" ).

is_auto_prefix(P) :-
    ( P == auto ; P == "auto" ).

render_pretrain(Prefix, Expr, AnsStr, Text) :-
    ( (is_auto_prefix(Prefix) ; is_none_prefix(Prefix)) ->
        format(string(Text), '~w = ~w', [Expr, AnsStr])
    ; format(string(Text), '~w ~w = ~w', [Prefix, Expr, AnsStr])
    ).

render_prompt(compute, Prefix, Lang, Expr, Prompt) :- !,
    ( is_auto_prefix(Prefix) ->
        get_tpl(Lang, compute, Fmt), format(string(Prompt), Fmt, [Expr])
    ; is_none_prefix(Prefix) ->
        format(string(Prompt), '~w =', [Expr])
    ; format(string(Prompt), '~w ~w =', [Prefix, Expr])
    ).

render_prompt(what_is, Prefix, Lang, Expr, Prompt) :- !,
    ( is_auto_prefix(Prefix) ->
        get_tpl(Lang, what_is, Fmt), format(string(Prompt), Fmt, [Expr])
    ; is_none_prefix(Prefix) ->
        format(string(Prompt), '~w =', [Expr])
    ; format(string(Prompt), '~w ~w?', [Prefix, Expr])
    ).

render_yes_no(Prefix, Lang, Expr, Shown, Prompt) :-
    ( is_auto_prefix(Prefix) ->
        get_tpl(Lang, is_eq, Fmt), format(string(Prompt), Fmt, [Expr, Shown])
    ; is_none_prefix(Prefix) ->
        format(string(Prompt), '~w = ~w?', [Expr, Shown])
    ; format(string(Prompt), '~w ~w = ~w?', [Prefix, Expr, Shown])
    ).

% ---------- entry point ----------

generate(Out) :-
    cfg(tasks, [sum, subtraction, multiplication, division], TasksRaw),
    cfg(digits, 2, Digits),
    cfg(modulus, 97, Mod),
    cfg(field, 'N', FieldRaw),
    cfg(option, as_pretrain, OptRaw),
    cfg(eval_task, regression, EvalRaw),
    cfg(lang, en, LangRaw),
    cfg(prompt_prefix, auto, Prefix),
    to_atom(FieldRaw, Field),
    to_atom(OptRaw, Option),
    to_atom(EvalRaw, EvalTask),
    to_atom(LangRaw, Lang),
    random_member(TaskRaw, TasksRaw),
    norm_task(TaskRaw, Task),
    ( Task == modular_addition ->
        sample_mod_add(Mod, Expr, AnsStr, AnsNum, A, B),
        format_mod_output(Option, EvalTask, Prefix, Lang, Mod, Expr, AnsStr, AnsNum, A, B, Out)
    ; op_symbol(Task, Op),
      sample_and_eval(Field, Task, Digits, SA, SB, AnsStr, AnsNum),
      format(string(Expr), '~w ~w ~w', [SA, Op, SB]),
      format_output(Option, EvalTask, Prefix, Lang, Field, Task, Expr, AnsStr, AnsNum, Out)
    ).

format_mod_output(as_pretrain, _, Prefix, _, _, Expr, AnsStr, _, _, _, Text) :- !,
    render_pretrain(Prefix, Expr, AnsStr, Text).

format_mod_output(as_benchmark, regression, Prefix, Lang, Mod, Expr, _, AnsNum, A, B, Out) :- !,
    render_prompt(compute, Prefix, Lang, Expr, Prompt),
    Out = _{text: Prompt, label: AnsNum, task: "modular_addition", field: "Z_p", modulus: Mod, a: A, b: B}.

format_mod_output(as_benchmark, yes_no, Prefix, Lang, Mod, Expr, AnsStr, AnsNum, A, B, Out) :- !,
    random_member(IsTrue, [true, false]),
    ( IsTrue == true -> Shown = AnsStr, get_tpl(Lang, yes, Label)
    ; perturb_mod(AnsNum, Mod, Shown), get_tpl(Lang, no, Label)
    ),
    render_yes_no(Prefix, Lang, Expr, Shown, Prompt),
    Out = _{text: Prompt, label: Label, task: "modular_addition", field: "Z_p", modulus: Mod, a: A, b: B}.

format_mod_output(as_benchmark, _, Prefix, Lang, Mod, Expr, AnsStr, _, A, B, Out) :-
    render_prompt(what_is, Prefix, Lang, Expr, Prompt),
    Out = _{text: Prompt, label: AnsStr, task: "modular_addition", field: "Z_p", modulus: Mod, a: A, b: B}.

format_output(as_pretrain, _, Prefix, _, _, _, Expr, AnsStr, _, Text) :- !,
    render_pretrain(Prefix, Expr, AnsStr, Text).

format_output(as_benchmark, regression, Prefix, Lang, Field, Task, Expr, _, AnsNum, Out) :- !,
    render_prompt(compute, Prefix, Lang, Expr, Prompt),
    atom_string(Field, FS), atom_string(Task, TS),
    Out = _{text: Prompt, label: AnsNum, task: TS, field: FS}.

format_output(as_benchmark, yes_no, Prefix, Lang, Field, Task, Expr, AnsStr, AnsNum, Out) :- !,
    random_member(IsTrue, [true, false]),
    ( IsTrue == true ->
        Shown = AnsStr, get_tpl(Lang, yes, Label)
    ; perturb_answer(Field, AnsNum, Wrong),
      ( Wrong == AnsStr -> Shown = "0" ; Shown = Wrong ),
      get_tpl(Lang, no, Label)
    ),
    render_yes_no(Prefix, Lang, Expr, Shown, Prompt),
    atom_string(Field, FS), atom_string(Task, TS),
    Out = _{text: Prompt, label: Label, task: TS, field: FS}.

format_output(as_benchmark, _, Prefix, Lang, Field, Task, Expr, AnsStr, _, Out) :-
    render_prompt(what_is, Prefix, Lang, Expr, Prompt),
    atom_string(Field, FS), atom_string(Task, TS),
    Out = _{text: Prompt, label: AnsStr, task: TS, field: FS}.
