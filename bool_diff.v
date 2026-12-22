(* Boolean differentiation formalization *)
From Coq Require Import Bool.Bool.
(* From Coq Require Import Arith.Arith. *)
From Coq Require Import Init.Nat.
From Coq Require Import Arith.EqNat.
From Coq Require Import Lists.List.
From Coq Require Import Arith.PeanoNat.
From Coq Require Import Lia.
Import ListNotations.

(* Boolean function type with fixed input/output lengths *)
Definition bool_fn := bool -> bool.

Definition xnorb (a b : bool) : bool :=
  Bool.eqb a b.

(* Boolean derivative operator - takes derivative with respect to one input position *)
Definition bool_deriv (f: bool_fn) (x: bool) : bool :=
  xorb (f x) (f (negb x)).

Definition bool_deriv_const (f: bool_fn): bool :=
  xorb (f true) (f false).


(* After your definitions, create a hint database *)
Create HintDb bool_deriv_db.
#[export] Hint Unfold bool_deriv bool_deriv_const xnorb xorb negb: bool_deriv_db.

Ltac mini_crush :=
  intros;
  autounfold with bool_deriv_db;
  apply xorb_comm || auto;
  simpl;
  try solve [trivial || reflexivity].

Ltac destruct_funcs :=
  match goal with
  | [ f : bool_fn |- _ ] => destruct (f true), (f false); mini_crush
  end.

Ltac find_and_destruct_funcs :=
  match goal with
  | [ |- context[?f true] ] =>
      case (f true)
  | [ |- context[?f false] ] =>
      case (f false)
  end.

Ltac destruct_bool :=
  match goal with
  | [ b : bool |- _ ] => destruct b; mini_crush
  end.

(* Move this before bool_crush *)
(* 2-bit unsigned integers as a pair of bools *)
Definition uint2 := (bool * bool)%type.  (* (b₁,b₀) where b₁ is MSB *)
Hint Unfold uint2: bool_deriv_db.

(* Then add the destruct tactic *)
Ltac destruct_uint2 :=
  match goal with
  | [ u : uint2 |- _ ] => destruct u as [? ?]
  end.

(* Now bool_crush can use it *)
Ltac bool_crush :=
  do 4 (
    mini_crush;
    try (match goal with
    | [ H: bool |- _ ] => destruct H; bool_crush
    | [ H: uint2 |- _ ] => destruct_uint2; bool_crush
    end); mini_crush
  );
  try solve [trivial || reflexivity].


Lemma bool_deriv_const_eq: forall (f: bool_fn),
  forall x: bool, bool_deriv_const f = bool_deriv f x.
Proof.
  bool_crush.
Qed.

(* Chain rule with explicit cases *)


(* Now the chain rule proof can be simpler *)

Definition satisfies_chain_rule_op (op: bool -> bool -> bool) : Prop := 
  forall (g f : bool_fn),
    bool_deriv_const (fun y => g (f y))
    = 
    op (bool_deriv_const f) (bool_deriv_const g)
.
Hint Unfold satisfies_chain_rule_op: bool_deriv_db.


Theorem chain_rule : satisfies_chain_rule_op andb.
Proof.
  bool_crush.
  case (f true), (f false), (g true), (g false); mini_crush.
Qed.

(* Some examples of derivatives of basic functions *)

Theorem const_deriv : forall (c: bool),
  bool_deriv_const (fun _ => c) = false.
Proof.
  bool_crush.
Qed.

Theorem id_deriv : forall x : bool,
  bool_deriv_const id = true.
Proof.
  bool_crush.
Qed.

Theorem not_deriv : forall x : bool,
  bool_deriv_const (fun x => negb x) = true.
Proof.
  bool_crush.
Qed.

(* Example from the document: f(x,w1,w2) = or(w1, and(w2,x)) *)
Definition example_fn (w1 w2 x: bool) :=
  orb w1 (andb w2 x).

Example deriv_w1_example : 
  let w1 := false in  (* starting value of w1 *)
  let w2 := true in   (* fixed value of w2 *)
  let x := true in    (* fixed input *)
  bool_deriv (fun d => example_fn d w2 x) w1 = false.
Proof.
  bool_crush.
Qed.

Example deriv_w2_example :
  let w1 := false in  (* fixed value of w1 *)
  let w2 := true in   (* starting value of w2 *)
  let x := true in    (* fixed input *)
  bool_deriv (fun d => example_fn w1 d x) w2 = true.
Proof.
  bool_crush.
Qed.


(* Generate all possible n-ary boolean functions *)
Fixpoint bool_fn_n (n: nat) : Type :=
  match n with
  | 0 => bool
  | S n' => bool -> bool_fn_n n'
  end.

Fixpoint build_fns (n: nat) : list (bool_fn_n n) :=
  match n with
  | 0 => [false; true] : list (bool_fn_n 0)
  | S n' => 
      let prev_fns := build_fns n': list (bool_fn_n n') in 
        (flat_map (fun f1: bool_fn_n n' =>
          map (fun f2 => fun x: bool => if x then f1 else f2) prev_fns
        ) prev_fns) : list (bool_fn_n (S n'))
  end.

(* Now binary operators are just build_fns 2 *)
Definition all_binary_ops : list (bool -> bool -> bool) :=
  build_fns 2.

(* Print truth table for all binary boolean operators *)
Definition print_truth_table (op: bool -> bool -> bool) : list bool :=
  [op false false; op false true; op true false; op true true].

Definition all_truth_tables : list (list bool) :=
  map print_truth_table all_binary_ops.

Eval compute in all_truth_tables.

(* Linearity of the derivative operator *)
Lemma deriv_distributes_over_xor : forall (f g : bool_fn),
  bool_deriv_const (fun x => xorb (f x) (g x)) = 
  xorb (bool_deriv_const f) (bool_deriv_const g).
Proof.
  bool_crush.
  case (f true), (f false), (g true), (g false); mini_crush.
Qed.

(* Multiplicativity of the derivative operator *)
Lemma deriv_multiplies_with_constant : forall (f : bool_fn) (c : bool),
  bool_deriv_const (fun x => andb c (f x)) = 
  andb c (bool_deriv_const f).
Proof.
  bool_crush.
Qed.

Lemma bool_deriv_product : forall (f g : bool_fn) (x : bool),
  bool_deriv_const (fun y => andb (f y) (g y)) = 
  xorb (xorb (andb (f x) (bool_deriv_const g))
       (andb (g x) (bool_deriv_const f))) (andb (bool_deriv_const f) (bool_deriv_const g)).
Proof.
  bool_crush;
    case (f true), (f false), (g true), (g false);
    mini_crush.
Qed.



(* Addition of 2-bit numbers using boolean operations *)
Definition uint2_add (a b: uint2) : uint2 :=
  let (a1,a0) := a in
  let (b1,b0) := b in
  let sum0 := xorb a0 b0 in
  let carry0 := andb a0 b0 in
  let sum1 := xorb (xorb a1 b1) carry0 in
  let carry1 := orb (andb a1 b1) (andb carry0 (xorb a1 b1)) in
  (sum1, sum0).

Hint Unfold uint2_add: bool_deriv_db.

(* The derivative of a uint2 function returns a uint2 of sensitivities *)
Definition uint2_deriv (f: uint2 -> uint2) (x: uint2) : uint2 :=
  let (x1,x0) := x in
  (* Derivative wrt each bit *)
  let d0 := bool_deriv_const (fun b => let y := f (x1,b) in fst y) in
  let d1 := bool_deriv_const (fun b => let y := f (b,x0) in fst y) in
  (d1,d0).

Hint Unfold uint2_deriv: bool_deriv_db.

(* First, let's prove the derivative of uint2_add is correct *)
Theorem uint2_add_deriv_correct : forall (a b: uint2),
  uint2_deriv (fun x => uint2_add x b) a =
  let (a1,a0) := a in
  let (b1,b0) := b in
  (* For each bit position, when does changing input affect output? *)
  (
    (* d1: derivative of MSB wrt a1 *)
    bool_deriv_const (fun x => 
      let sum1 := xorb (xorb x b1) (andb a0 b0) in
      sum1),
    (* d0: derivative of MSB wrt a0 *)
    bool_deriv_const (fun x =>
      let carry0 := andb x b0 in
      let sum1 := xorb (xorb a1 b1) carry0 in
      sum1)
  ).
Proof.
  bool_crush.
Qed.

(* First define the bit-by-bit boolean circuit for addition *)
Definition uint2_add_bool (a b: uint2) : uint2 :=
  let (a1,a0) := a in
  let (b1,b0) := b in
  let sum0 := xorb a0 b0 in
  let carry0 := andb a0 b0 in
  let sum1 := xorb (xorb a1 b1) carry0 in
  let carry1 := orb (andb a1 b1) (andb carry0 (xorb a1 b1)) in
  (sum1, sum0).

(* Now prove that the derivatives match *)
Theorem uint2_deriv_matches_bool : forall (a b: uint2),
  uint2_deriv (fun x => uint2_add x b) a =
  let (a1,a0) := a in
  let (b1,b0) := b in
  (
    (* MSB derivative using boolean circuit *)
    bool_deriv_const (fun x => 
      let sum0 := xorb a0 b0 in
      let carry0 := andb a0 b0 in
      xorb (xorb x b1) carry0),
    (* LSB derivative using boolean circuit *)
    bool_deriv_const (fun x =>
      let carry0 := andb x b0 in
      xorb (xorb a1 b1) carry0)
  ).
Proof.
  bool_crush.
Qed.

(* n-bit unsigned integer as a list of n bools *)
Definition uint (n: nat) := {l: list bool | length l = n}.

(* Helper to construct uint *)
Definition mk_uint {n: nat} (l: list bool) (pf: length l = n) : uint n :=
  exist _ l pf.

(* Get bit at position i *)
Definition get_bit {n: nat} (i: nat) (x: uint n) : bool :=
  nth i (proj1_sig x) false.

(* General scan function that preserves length *)
Fixpoint scan {A B S: Type} (f: S -> A -> S * B) (s: S) (l: list A) : list B :=
  match l with
  | [] => []
  | x::xs => 
    let (s', y) := f s x in
    y :: scan f s' xs
  end.

(* Prove it preserves length *)
Lemma scan_length: forall {A B S} l s (f: S -> A -> S * B),
  length (scan f s l) = length l.
Proof.
  induction l; auto.
  intros.
  simpl.
  destruct (f s a).
  simpl.
  rewrite IHl.
  trivial.
Qed.

(* Prove combine preserves length of shorter list *)
Lemma combine_length: forall {A B} (l1: list A) (l2: list B),
  length l1 = length l2 ->
  length (combine l1 l2) = length l1.
Proof.
  induction l1, l2; simpl; auto.
Qed.

(* Now we can define addition using scan on zipped bits *)
Program Definition uint_add {n: nat} (a b: uint n) : uint n :=
  let add_bit carry (ab: bool * bool) := 
    let (a0, b0) := ab in
    let sum := xorb (xorb a0 b0) carry in
    let carry' := orb (andb a0 b0) (andb carry (xorb a0 b0)) in
    (carry', sum) in
  let bits := scan add_bit false (combine (proj1_sig a) (proj1_sig b)) in
  mk_uint bits _.
Next Obligation.
  destruct a, b. simpl.
  rewrite scan_length.
  rewrite combine_length; auto.
  rewrite e.
  auto.
Qed.

(* Helper to set nth element of a list, requires n < length l *)
Fixpoint set_nth {A} (l: list A) (i: nat) (x: A) : list A :=
  match l, i with
  | h::t, 0 => x::t
  | h::t, S i' => h :: set_nth t i' x
  | [], _ => []
  end.

(* Prove set_nth preserves length *)
Lemma set_nth_length: forall {A} l n (x: A),
  length (set_nth l n x) = length l.
Proof.
  induction l; intros; simpl;auto.
  destruct n. auto.
  simpl.
  rewrite IHl; lia.
Qed.

(* Now we can define the derivative *)
Program Definition uint_deriv {n: nat} (f: uint n -> uint n) (x: uint n) : uint n :=
  mk_uint
    (map (fun i => 
      bool_deriv_const (fun b => 
        let x' := set_nth (proj1_sig x) i b in
        get_bit i (f (mk_uint x' _))))
    (seq 0 n))
    _.
Next Obligation.
  rewrite set_nth_length.
  destruct x; auto.
Qed.
Next Obligation.
  rewrite length_map.
  rewrite length_seq.
  trivial.
Qed.

(* Fast implementation of uint2_add derivative *)
Definition uint2_add_deriv_fast (a b: uint2) : uint2 :=
  let (a1,a0) := a in
  let (b1,b0) := b in
  (true,    (* MSB always sensitive due to XOR *)
   b0).     (* LSB affects MSB only when b0 is true (carry) *)

(* Prove it matches the bit-by-bit derivative *)
Theorem uint2_add_deriv_fast_correct: forall (a b: uint2),
  uint2_add_deriv_fast a b = uint2_deriv (fun x => uint2_add x b) a.
Proof.
  bool_crush.
Qed.



(* ------------------------------------------------------------------ *)
(* When is the chain rule exact?                                       *)
(* chain_rule above covers one path from x to the output. When x        *)
(* reaches the output along two paths, a second-order term appears.    *)
(* ------------------------------------------------------------------ *)

(* Does flipping b change whether flipping a matters? *)
Definition bool_deriv2 (g: bool -> bool -> bool) (a b: bool) : bool :=
  xorb (xorb (g a b) (g (negb a) b))
       (xorb (g a (negb b)) (g (negb a) (negb b))).

(* The usual rule: XOR the contributions of the two paths *)
Definition first_order (g: bool -> bool -> bool) (a b da db: bool) : bool :=
  xorb (andb da (bool_deriv (fun y => g y b) a))
       (andb db (bool_deriv (fun y => g a y) b)).

(* What the usual rule leaves out *)
Definition interaction (g: bool -> bool -> bool) (a b da db: bool) : bool :=
  andb (andb da db) (bool_deriv2 g a b).

Ltac case_binary g :=
  repeat match goal with
  | [ |- context[g ?a ?b] ] => destruct (g a b)
  end.

Lemma gate_flip : forall (g: bool -> bool -> bool) (a b da db: bool),
  xorb (g a b) (g (xorb a da) (xorb b db)) =
  xorb (first_order g a b da db) (interaction g a b da db).
Proof.
  intros. unfold first_order, interaction, bool_deriv2, bool_deriv.
  destruct a, b, da, db; simpl; case_binary g; reflexivity.
Qed.

Theorem chain_rule_two_paths :
  forall (g: bool -> bool -> bool) (f1 f2: bool_fn) (x: bool),
  bool_deriv (fun y => g (f1 y) (f2 y)) x =
  xorb (first_order g (f1 x) (f2 x) (bool_deriv f1 x) (bool_deriv f2 x))
       (interaction g (f1 x) (f2 x) (bool_deriv f1 x) (bool_deriv f2 x)).
Proof.
  intros. rewrite <- gate_flip. unfold bool_deriv.
  destruct (f1 x), (f1 (negb x)), (f2 x), (f2 (negb x)); reflexivity.
Qed.

(* So the usual rule is exact precisely when the interaction vanishes *)
Theorem first_order_exact_iff :
  forall (g: bool -> bool -> bool) (f1 f2: bool_fn) (x: bool),
  bool_deriv (fun y => g (f1 y) (f2 y)) x =
    first_order g (f1 x) (f2 x) (bool_deriv f1 x) (bool_deriv f2 x)
  <-> interaction g (f1 x) (f2 x) (bool_deriv f1 x) (bool_deriv f2 x) = false.
Proof.
  intros. rewrite chain_rule_two_paths.
  destruct (first_order _ _ _ _ _), (interaction _ _ _ _ _); simpl;
    split; intro H; try reflexivity; discriminate H.
Qed.

(* Whole circuits. A variable may occur many times, which models fan-out. *)
Inductive circuit : Type :=
  | Const (c: bool)
  | Var (i: nat)
  | Gate (g: bool -> bool -> bool) (l r: circuit).

Definition env := nat -> bool.

Definition flip (e: env) (i: nat) : env :=
  fun j => if Nat.eqb i j then negb (e j) else e j.

Fixpoint eval (e: env) (c: circuit) : bool :=
  match c with
  | Const b => b
  | Var j => e j
  | Gate g l r => g (eval e l) (eval e r)
  end.

(* Ground truth: flip input i, rerun, compare *)
Definition sensitivity (e: env) (i: nat) (c: circuit) : bool :=
  xorb (eval e c) (eval (flip e i) c).

(* Forward propagation, with the interaction term *)
Fixpoint forward_sens (e: env) (i: nat) (c: circuit) : bool :=
  match c with
  | Const _ => false
  | Var j => Nat.eqb i j
  | Gate g l r =>
      let a := eval e l in let b := eval e r in
      let da := forward_sens e i l in let db := forward_sens e i r in
      xorb (first_order g a b da db) (interaction g a b da db)
  end.

(* Reverse mode: push s down from the output, XOR where paths meet *)
Fixpoint backprop (e: env) (i: nat) (s: bool) (c: circuit) : bool :=
  match c with
  | Const _ => false
  | Var j => andb s (Nat.eqb i j)
  | Gate g l r =>
      let a := eval e l in let b := eval e r in
      xorb (backprop e i (andb s (bool_deriv (fun y => g y b) a)) l)
           (backprop e i (andb s (bool_deriv (fun y => g a y) b)) r)
  end.

Theorem forward_sens_exact : forall e i c,
  forward_sens e i c = sensitivity e i c.
Proof.
  intros e i c. unfold sensitivity.
  induction c as [b | j | g l IHl r IHr]; simpl.
  - destruct b; reflexivity.
  - unfold flip. destruct (Nat.eqb i j), (e j); reflexivity.
  - rewrite IHl, IHr, <- gate_flip.
    destruct (eval e l), (eval (flip e i) l), (eval e r), (eval (flip e i) r);
      reflexivity.
Qed.

(* No gate sees input i arrive on both sides at once *)
Fixpoint no_reconvergence (e: env) (i: nat) (c: circuit) : Prop :=
  match c with
  | Gate _ l r =>
      andb (sensitivity e i l) (sensitivity e i r) = false
      /\ no_reconvergence e i l /\ no_reconvergence e i r
  | _ => True
  end.

Theorem backprop_exact : forall e i c,
  no_reconvergence e i c ->
  forall s, backprop e i s c = andb s (sensitivity e i c).
Proof.
  intros e i c. induction c as [b | j | g l IHl r IHr]; intros H s.
  - simpl. unfold sensitivity. destruct s, b; reflexivity.
  - rewrite <- forward_sens_exact. reflexivity.
  - destruct H as [Hs [Hl Hr]]. simpl. rewrite IHl, IHr by assumption.
    rewrite <- (forward_sens_exact e i (Gate g l r)). simpl.
    rewrite !forward_sens_exact. unfold interaction. rewrite Hs.
    unfold first_order.
    destruct s, (sensitivity e i l), (sensitivity e i r),
      (bool_deriv (fun y => g y (eval e r)) (eval e l)),
      (bool_deriv (fun y => g (eval e l) y) (eval e r)); reflexivity.
Qed.

(* The smallest failure: a AND a. Flipping a matters, backprop says no. *)
Example backprop_misses_reuse :
  let e := fun _ => true in
  let c := Gate andb (Var 0) (Var 0) in
  backprop e 0 true c = false /\ sensitivity e 0 c = true.
Proof. split; reflexivity. Qed.

(* ------------------------------------------------------------------ *)
(* Composition through a neuron: XOR, integer sum, threshold          *)
(* ------------------------------------------------------------------ *)
From Coq Require Import ZArith.
Open Scope Z_scope.

(* +1 if a flip of b raises it, -1 if it lowers it *)
Definition direction (b: bool) : Z := if b then -1 else 1.

(* Number of TRUEs of xor(x, w) over the inputs of one neuron *)
Fixpoint xor_count (l: list (bool * bool)) : Z :=
  match l with
  | [] => 0
  | (x, w) :: rest => Z.b2z (xorb x w) + xor_count rest
  end.

Lemma xor_count_app : forall l1 l2,
  xor_count (l1 ++ l2) = xor_count l1 + xor_count l2.
Proof.
  induction l1 as [| [x w] l1 IH]; intros; simpl; [reflexivity | rewrite IH; lia].
Qed.

(* Flipping any one weight moves the sum by exactly one, in a known direction *)
Theorem flip_weight_moves_sum : forall l1 x w l2,
  xor_count (l1 ++ (x, negb w) :: l2) =
  xor_count (l1 ++ (x, w) :: l2) + direction x * direction w.
Proof.
  intros. rewrite !xor_count_app. destruct x, w; cbn [xor_count xorb negb Z.b2z direction]; lia.
Qed.

Definition fires (tau s: Z) : bool := tau <=? s.

(* Change of the output when the sum moves by d *)
Definition output_change (tau s d: Z) : Z :=
  Z.b2z (fires tau (s + d)) - Z.b2z (fires tau s).

(* The derivative in deep_boolean.typ: the change when s goes to s + 1 *)
Definition step_up (tau s: Z) : Z := if s =? tau - 1 then 1 else 0.

Ltac threshold_cases :=
  unfold output_change, step_up, fires;
  repeat match goal with
  | [ |- context[?a <=? ?b] ] => destruct (Z.leb_spec a b)
  | [ |- context[?a =? ?b] ] => destruct (Z.eqb_spec a b)
  end; simpl; try lia.

(* A move down from s is the reverse of a move up from s - 1 *)
Theorem threshold_rule_up : forall tau s,
  output_change tau s 1 = step_up tau s.
Proof. intros. threshold_cases. Qed.

Theorem threshold_rule_down : forall tau s,
  output_change tau s (-1) = - step_up tau (s - 1).
Proof. intros. threshold_cases. Qed.

(* Multiplying the derivative at s by the direction is wrong for a neuron
   sitting exactly on its threshold: it turns off, the rule says it stays. *)
Theorem naive_threshold_rule_fails_down : forall tau,
  output_change tau tau (-1) = -1 /\ step_up tau tau * (-1) = 0.
Proof. intros. split; threshold_cases. Qed.

(* ... and that is one of only two places where it is wrong *)
Theorem naive_threshold_rule_down_iff : forall tau s,
  output_change tau s (-1) = step_up tau s * (-1)
  <-> (s <> tau /\ s <> tau - 1).
Proof.
  intros. rewrite threshold_rule_down. unfold step_up.
  destruct (Z.eqb_spec (s - 1) (tau - 1)), (Z.eqb_spec s (tau - 1)); lia.
Qed.

(* Several inputs changing together: only the total move matters. Adding up
   the effect of each input alone can miss the crossing. *)
Example separate_effects_miss_joint_crossing :
  output_change 2 0 1 + output_change 2 0 1 = 0 /\ output_change 2 0 2 = 1.
Proof. split; reflexivity. Qed.

(* ------------------------------------------------------------------ *)
(* The same neuron built only from gates                              *)
(* No integer rule is needed: the gate rules above already give it.   *)
(* ------------------------------------------------------------------ *)
Close Scope Z_scope.

Definition count (l: list bool) : nat := length (filter (fun b => b) l).

(* At least k of (x :: xs): at least k of xs, or x and at least k-1 of xs *)
Fixpoint at_least (k: nat) (cs: list circuit) : circuit :=
  match k, cs with
  | O, _ => Const true
  | S _, [] => Const false
  | S k', c :: rest => Gate orb (at_least k rest) (Gate andb c (at_least k' rest))
  end.

Theorem at_least_counts : forall e cs k,
  eval e (at_least k cs) = Nat.leb k (count (map (eval e) cs)).
Proof.
  intros e cs. induction cs as [| c rest IH]; intros [| k]; try reflexivity.
  cbn [at_least eval map]. rewrite !IH. unfold count.
  cbn [filter]. destruct (eval e c); cbn [length].
  - destruct (Nat.leb_spec (S k) (length (filter (fun b => b) (map (eval e) rest)))),
      (Nat.leb_spec k (length (filter (fun b => b) (map (eval e) rest)))),
      (Nat.leb_spec (S k) (S (length (filter (fun b => b) (map (eval e) rest)))));
      try reflexivity; lia.
  - destruct (Nat.leb (S k) _), (Nat.leb k _); reflexivity.
Qed.

(* One flip: it matters exactly when the OTHER inputs count to k-1. In terms of
   the full sum s that is s = k-1 if x was off and s = k if x was on. *)
Theorem threshold_deriv : forall (xs: list bool) (k: nat) (x: bool),
  bool_deriv (fun y => Nat.leb (S k) (count (y :: xs))) x = Nat.eqb (count xs) k.
Proof.
  intros. unfold bool_deriv, count. destruct x; cbn [filter negb length];
  destruct (Nat.eqb_spec (length (filter (fun b => b) xs)) k),
    (Nat.leb_spec (S k) (length (filter (fun b => b) xs))),
    (Nat.leb_spec (S k) (S (length (filter (fun b => b) xs))));
    try reflexivity; lia.
Qed.

(* Any set d of inputs flipping together, through any circuit *)
Definition flip_set (e d: env) : env := fun j => xorb (e j) (d j).

Fixpoint forward_change (e d: env) (c: circuit) : bool :=
  match c with
  | Const _ => false
  | Var j => d j
  | Gate g l r =>
      let a := eval e l in let b := eval e r in
      let da := forward_change e d l in let db := forward_change e d r in
      xorb (first_order g a b da db) (interaction g a b da db)
  end.

Theorem forward_change_exact : forall e d c,
  forward_change e d c = xorb (eval e c) (eval (flip_set e d) c).
Proof.
  intros e d c. induction c as [b | j | g l IHl r IHr]; simpl.
  - destruct b; reflexivity.
  - unfold flip_set. destruct (e j), (d j); reflexivity.
  - rewrite IHl, IHr, <- gate_flip.
    destruct (eval e l), (eval (flip_set e d) l),
      (eval e r), (eval (flip_set e d) r); reflexivity.
Qed.

(* A Boolean neuron on arbitrary sub-circuits, so layers can be stacked *)
Definition neuron (tau: nat) (inputs weights: list circuit) : circuit :=
  at_least tau (map (fun p => Gate xorb (fst p) (snd p)) (combine inputs weights)).

(* Joint flips of inputs and weights give the exact change of the integer test *)
Corollary neuron_change_exact : forall e d tau xs ws,
  let sum v := count (map (fun p => xorb (eval v (fst p)) (eval v (snd p))) (combine xs ws)) in
  forward_change e d (neuron tau xs ws) =
  xorb (Nat.leb tau (sum e)) (Nat.leb tau (sum (flip_set e d))).
Proof.
  intros. rewrite forward_change_exact. unfold neuron.
  rewrite !at_least_counts, !map_map. reflexivity.
Qed.

(* Reverse mode through one neuron is exact when its inputs are distinct: the
   two copies of rest in at_least are never sensitive at the same time. *)
Lemma count_flip_absent : forall e i js, ~ In i js ->
  map (eval (flip e i)) (map Var js) = map (eval e) (map Var js).
Proof.
  intros e i js. induction js as [| j js IH]; intros H; [reflexivity |].
  simpl in *. rewrite IH by tauto. unfold flip.
  destruct (Nat.eqb_spec i j); [exfalso; auto | reflexivity].
Qed.

Lemma count_flip_close : forall e i js, NoDup js ->
  let m := count (map (eval e) (map Var js)) in
  let m' := count (map (eval (flip e i)) (map Var js)) in
  m <= S m' /\ m' <= S m.
Proof.
  intros e i js H. induction H as [| j js Hj H IH]; [simpl; lia |].
  destruct (Nat.eqb_spec i j) as [-> | Hij].
  - cbn [map]. rewrite (count_flip_absent e j js Hj). cbn [eval].
    unfold count. cbn [filter]. destruct (e j), (flip e j j); cbn [length]; lia.
  - cbn [map eval]. replace (flip e i j) with (e j)
      by (unfold flip; destruct (Nat.eqb_spec i j); [contradiction | reflexivity]).
    unfold count in *. cbn [filter]. destruct (e j); cbn [length]; lia.
Qed.

Lemma neuron_no_reconvergence : forall e i js, NoDup js ->
  forall k, no_reconvergence e i (at_least k (map Var js)).
Proof.
  intros e i js H. induction H as [| j js Hj H IH]; intros [| k];
    try exact I.
  cbn [map at_least no_reconvergence].
  repeat split; auto.
  - unfold sensitivity. cbn [eval]. rewrite !at_least_counts.
    destruct (Nat.eqb_spec i j) as [-> | Hij].
    + rewrite (count_flip_absent e j js Hj), xorb_nilpotent. reflexivity.
    + replace (flip e i j) with (e j)
        by (unfold flip; destruct (Nat.eqb_spec i j); [contradiction | reflexivity]).
      pose proof (count_flip_close e i js H) as C. cbv zeta in C.
      set (m := count (map (eval e) (map Var js))) in *.
      set (m' := count (map (eval (flip e i)) (map Var js))) in *.
      destruct (e j), (Nat.leb_spec (S k) m), (Nat.leb_spec (S k) m'),
        (Nat.leb_spec k m), (Nat.leb_spec k m'); try reflexivity; lia.
  - unfold sensitivity. rewrite !at_least_counts. cbn [eval].
    destruct (Nat.eqb_spec i j) as [-> | Hij].
    + rewrite (count_flip_absent e j js Hj), xorb_nilpotent, andb_false_r. reflexivity.
    + unfold flip at 1. destruct (Nat.eqb_spec i j); [contradiction |].
      rewrite xorb_nilpotent. reflexivity.
Qed.

Theorem neuron_backprop_exact : forall e i js k, NoDup js ->
  forall s, backprop e i s (at_least k (map Var js)) =
            andb s (sensitivity e i (at_least k (map Var js))).
Proof. intros. apply backprop_exact, neuron_no_reconvergence. assumption. Qed.

(* It fails once two inputs move together, which is what happens when one
   hidden unit reaches a later neuron along two paths. *)
Example neuron_backprop_fails_when_shared :
  let e := fun _ => true in
  let c := at_least 2 [Var 0; Var 0] in
  backprop e 0 true c = false /\ sensitivity e 0 c = true.
Proof. split; reflexivity. Qed.
