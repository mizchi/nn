///|
#derive(Show, Eq)
struct BenchArgs {
  steps : Int32
  long_steps : Int32?
  warmup : Int32
  batch_size : Int32
  seq_len : Int32
  d_model : Int32
  num_heads : Int32
  num_layers : Int32
  d_ff : Int32
  lr : Float
  seed : Int32
  print_every : Int32
  repeat : Int32
  sweep : Bool
  adamw : Bool
  shard_meta : String?
  shard_max_shards : Int32?
  shard_max_tokens : Int32?
  eval_every : Int32
  eval_steps : Int32
  checkpoint_every : Int32
  checkpoint_path : String?
  resume_checkpoint : String?
  log_jsonl : String?
  preview_prompt_ids : Array[Int32]?
  preview_prompt_text : String?
  preview_new_tokens : Int32
  preview_temperature : Float?
  preview_seed : Int32
}

///|
fn bench_args_default() -> BenchArgs {
  {
    steps: 40,
    long_steps: None,
    warmup: 5,
    batch_size: 8,
    seq_len: 32,
    d_model: 64,
    num_heads: 4,
    num_layers: 2,
    d_ff: 256,
    lr: Float::from_double(0.005),
    seed: 42,
    print_every: 10,
    repeat: 256,
    sweep: false,
    adamw: false,
    shard_meta: None,
    shard_max_shards: None,
    shard_max_tokens: None,
    eval_every: 0,
    eval_steps: 8,
    checkpoint_every: 0,
    checkpoint_path: None,
    resume_checkpoint: None,
    log_jsonl: None,
    preview_prompt_ids: None,
    preview_prompt_text: None,
    preview_new_tokens: 32,
    preview_temperature: None,
    preview_seed: 42,
  }
}

///|
fn parse_positive_int(name : String, value : String) -> Result[Int32, String] {
  let parsed = Ok(@string.parse_int(value)) catch { error => Err(error) }
  match parsed {
    Ok(v) => if v > 0 { Ok(v) } else { Err(name + " must be > 0") }
    Err(err) => Err("invalid " + name + ": " + err.to_string())
  }
}

///|
fn parse_nonnegative_int(
  name : String,
  value : String,
) -> Result[Int32, String] {
  let parsed = Ok(@string.parse_int(value)) catch { error => Err(error) }
  match parsed {
    Ok(v) => if v >= 0 { Ok(v) } else { Err(name + " must be >= 0") }
    Err(err) => Err("invalid " + name + ": " + err.to_string())
  }
}

///|
fn parse_positive_float(name : String, value : String) -> Result[Float, String] {
  let parsed = Ok(@string.parse_double(value)) catch { error => Err(error) }
  match parsed {
    Ok(v) =>
      if v > 0.0 {
        Ok(Float::from_double(v))
      } else {
        Err(name + " must be > 0")
      }
    Err(err) => Err("invalid " + name + ": " + err.to_string())
  }
}

///|
fn parse_prompt_ids_csv(value : String) -> Result[Array[Int32], String] {
  let ids : Array[Int32] = []
  for part in value.split(",") {
    let token = part.to_owned().trim().to_owned()
    if token.length() == 0 {
      return Err("invalid preview-prompt-ids: empty token")
    }
    let id = match parse_nonnegative_int("preview-prompt-ids", token) {
      Ok(v) => v
      Err(msg) => return Err(msg)
    }
    ids.push(id)
  }
  if ids.length() == 0 {
    return Err("preview-prompt-ids must not be empty")
  }
  Ok(ids)
}

///|
fn print_usage(program : String) -> Unit {
  println("Usage: " + program + " [options]")
  println("  --steps N         measured steps (default 40)")
  println("  --long-steps N    long training mode with total measured steps")
  println("  --warmup N        warmup steps (default 5)")
  println("  --batch-size N    mini-batch size (default 8)")
  println("  --seq-len N       sequence length (default 32)")
  println("  --d-model N       model width (default 64)")
  println("  --heads N         number of heads (default 4)")
  println("  --layers N        number of layers (default 2)")
  println("  --d-ff N          FFN hidden size (default 256)")
  println("  --lr X            learning rate (default 0.005)")
  println("  --seed N          RNG seed (default 42)")
  println("  --print-every N   progress interval (default 10)")
  println("  --repeat N        corpus repeat count (default 256)")
  println("  --sweep           sweep seq/head/layer combinations")
  println("  --adamw           use AdamW optimizer (default SGD)")
  println("  --shard-meta P    meta.json path for token shards")
  println("  --shard-max-shards N limit number of shard files to load")
  println("  --shard-max-tokens N limit number of token ids to load")
  println("  --eval-every N    run eval every N steps in long mode (default 0)")
  println("  --eval-steps N    eval mini-steps per run (default 8)")
  println("  --checkpoint-every N write checkpoint every N steps (default 0)")
  println("  --checkpoint-path P checkpoint file path")
  println("  --resume-checkpoint P resume from checkpoint file")
  println("  --log-jsonl P     append training/eval events as JSONL")
  println("  --preview-prompt-ids CSV run generation preview from token ids")
  println("  --preview-prompt-text S run generation preview from prompt text")
  println(
    "  --preview-new-tokens N max generated tokens for preview (default 32)",
  )
  println("  --preview-temperature X sampling temperature (>0, default greedy)")
  println("  --preview-seed N  sampling RNG seed for preview (default 42)")
}

///|
fn parse_args(args : Array[String]) -> Result[BenchArgs, String] {
  let default = bench_args_default()
  let mut steps = default.steps
  let mut long_steps : Int32? = default.long_steps
  let mut warmup = default.warmup
  let mut batch_size = default.batch_size
  let mut seq_len = default.seq_len
  let mut d_model = default.d_model
  let mut num_heads = default.num_heads
  let mut num_layers = default.num_layers
  let mut d_ff = default.d_ff
  let mut lr = default.lr
  let mut seed = default.seed
  let mut print_every = default.print_every
  let mut repeat = default.repeat
  let mut sweep = default.sweep
  let mut adamw = default.adamw
  let mut shard_meta : String? = default.shard_meta
  let mut shard_max_shards : Int32? = default.shard_max_shards
  let mut shard_max_tokens : Int32? = default.shard_max_tokens
  let mut eval_every = default.eval_every
  let mut eval_steps = default.eval_steps
  let mut checkpoint_every = default.checkpoint_every
  let mut checkpoint_path : String? = default.checkpoint_path
  let mut resume_checkpoint : String? = default.resume_checkpoint
  let mut log_jsonl : String? = default.log_jsonl
  let mut preview_prompt_ids : Array[Int32]? = default.preview_prompt_ids
  let mut preview_prompt_text : String? = default.preview_prompt_text
  let mut preview_new_tokens = default.preview_new_tokens
  let mut preview_temperature : Float? = default.preview_temperature
  let mut preview_seed = default.preview_seed
  let mut i = 1
  while i < args.length() {
    let arg = args[i]
    if arg == "--help" || arg == "-h" {
      return Err("help")
    }
    if arg == "--sweep" {
      sweep = true
      i = i + 1
      continue
    }
    if arg == "--adamw" {
      adamw = true
      i = i + 1
      continue
    }
    if arg == "--steps" {
      if i + 1 >= args.length() {
        return Err("missing value for --steps")
      }
      match parse_positive_int("steps", args[i + 1]) {
        Ok(v) => steps = v
        Err(msg) => return Err(msg)
      }
      i = i + 2
      continue
    }
    if arg == "--long-steps" {
      if i + 1 >= args.length() {
        return Err("missing value for --long-steps")
      }
      match parse_positive_int("long-steps", args[i + 1]) {
        Ok(v) => long_steps = Some(v)
        Err(msg) => return Err(msg)
      }
      i = i + 2
      continue
    }
    if arg.has_prefix("--steps=") {
      let view = arg.sub(start=8) catch {
        _ => return Err("invalid --steps value")
      }
      match parse_positive_int("steps", view.to_owned()) {
        Ok(v) => steps = v
        Err(msg) => return Err(msg)
      }
      i = i + 1
      continue
    }
    if arg.has_prefix("--long-steps=") {
      let view = arg.sub(start=13) catch {
        _ => return Err("invalid --long-steps value")
      }
      match parse_positive_int("long-steps", view.to_owned()) {
        Ok(v) => long_steps = Some(v)
        Err(msg) => return Err(msg)
      }
      i = i + 1
      continue
    }
    if arg == "--warmup" {
      if i + 1 >= args.length() {
        return Err("missing value for --warmup")
      }
      match parse_nonnegative_int("warmup", args[i + 1]) {
        Ok(v) => warmup = v
        Err(msg) => return Err(msg)
      }
      i = i + 2
      continue
    }
    if arg.has_prefix("--warmup=") {
      let view = arg.sub(start=9) catch {
        _ => return Err("invalid --warmup value")
      }
      match parse_nonnegative_int("warmup", view.to_owned()) {
        Ok(v) => warmup = v
        Err(msg) => return Err(msg)
      }
      i = i + 1
      continue
    }
    if arg == "--batch-size" {
      if i + 1 >= args.length() {
        return Err("missing value for --batch-size")
      }
      match parse_positive_int("batch-size", args[i + 1]) {
        Ok(v) => batch_size = v
        Err(msg) => return Err(msg)
      }
      i = i + 2
      continue
    }
    if arg.has_prefix("--batch-size=") {
      let view = arg.sub(start=13) catch {
        _ => return Err("invalid --batch-size value")
      }
      match parse_positive_int("batch-size", view.to_owned()) {
        Ok(v) => batch_size = v
        Err(msg) => return Err(msg)
      }
      i = i + 1
      continue
    }
    if arg == "--seq-len" {
      if i + 1 >= args.length() {
        return Err("missing value for --seq-len")
      }
      match parse_positive_int("seq-len", args[i + 1]) {
        Ok(v) => seq_len = v
        Err(msg) => return Err(msg)
      }
      i = i + 2
      continue
    }
    if arg.has_prefix("--seq-len=") {
      let view = arg.sub(start=10) catch {
        _ => return Err("invalid --seq-len value")
      }
      match parse_positive_int("seq-len", view.to_owned()) {
        Ok(v) => seq_len = v
        Err(msg) => return Err(msg)
      }
      i = i + 1
      continue
    }
    if arg == "--d-model" {
      if i + 1 >= args.length() {
        return Err("missing value for --d-model")
      }
      match parse_positive_int("d-model", args[i + 1]) {
        Ok(v) => d_model = v
        Err(msg) => return Err(msg)
      }
      i = i + 2
      continue
    }
    if arg.has_prefix("--d-model=") {
      let view = arg.sub(start=10) catch {
        _ => return Err("invalid --d-model value")
      }
      match parse_positive_int("d-model", view.to_owned()) {
        Ok(v) => d_model = v
        Err(msg) => return Err(msg)
      }
      i = i + 1
      continue
    }
    if arg == "--heads" {
      if i + 1 >= args.length() {
        return Err("missing value for --heads")
      }
      match parse_positive_int("heads", args[i + 1]) {
        Ok(v) => num_heads = v
        Err(msg) => return Err(msg)
      }
      i = i + 2
      continue
    }
    if arg.has_prefix("--heads=") {
      let view = arg.sub(start=8) catch {
        _ => return Err("invalid --heads value")
      }
      match parse_positive_int("heads", view.to_owned()) {
        Ok(v) => num_heads = v
        Err(msg) => return Err(msg)
      }
      i = i + 1
      continue
    }
    if arg == "--layers" {
      if i + 1 >= args.length() {
        return Err("missing value for --layers")
      }
      match parse_positive_int("layers", args[i + 1]) {
        Ok(v) => num_layers = v
        Err(msg) => return Err(msg)
      }
      i = i + 2
      continue
    }
    if arg.has_prefix("--layers=") {
      let view = arg.sub(start=9) catch {
        _ => return Err("invalid --layers value")
      }
      match parse_positive_int("layers", view.to_owned()) {
        Ok(v) => num_layers = v
        Err(msg) => return Err(msg)
      }
      i = i + 1
      continue
    }
    if arg == "--d-ff" {
      if i + 1 >= args.length() {
        return Err("missing value for --d-ff")
      }
      match parse_positive_int("d-ff", args[i + 1]) {
        Ok(v) => d_ff = v
        Err(msg) => return Err(msg)
      }
      i = i + 2
      continue
    }
    if arg.has_prefix("--d-ff=") {
      let view = arg.sub(start=7) catch {
        _ => return Err("invalid --d-ff value")
      }
      match parse_positive_int("d-ff", view.to_owned()) {
        Ok(v) => d_ff = v
        Err(msg) => return Err(msg)
      }
      i = i + 1
      continue
    }
    if arg == "--lr" {
      if i + 1 >= args.length() {
        return Err("missing value for --lr")
      }
      match parse_positive_float("lr", args[i + 1]) {
        Ok(v) => lr = v
        Err(msg) => return Err(msg)
      }
      i = i + 2
      continue
    }
    if arg.has_prefix("--lr=") {
      let view = arg.sub(start=5) catch {
        _ => return Err("invalid --lr value")
      }
      match parse_positive_float("lr", view.to_owned()) {
        Ok(v) => lr = v
        Err(msg) => return Err(msg)
      }
      i = i + 1
      continue
    }
    if arg == "--seed" {
      if i + 1 >= args.length() {
        return Err("missing value for --seed")
      }
      match parse_nonnegative_int("seed", args[i + 1]) {
        Ok(v) => seed = v
        Err(msg) => return Err(msg)
      }
      i = i + 2
      continue
    }
    if arg.has_prefix("--seed=") {
      let view = arg.sub(start=7) catch {
        _ => return Err("invalid --seed value")
      }
      match parse_nonnegative_int("seed", view.to_owned()) {
        Ok(v) => seed = v
        Err(msg) => return Err(msg)
      }
      i = i + 1
      continue
    }
    if arg == "--print-every" {
      if i + 1 >= args.length() {
        return Err("missing value for --print-every")
      }
      match parse_positive_int("print-every", args[i + 1]) {
        Ok(v) => print_every = v
        Err(msg) => return Err(msg)
      }
      i = i + 2
      continue
    }
    if arg.has_prefix("--print-every=") {
      let view = arg.sub(start=14) catch {
        _ => return Err("invalid --print-every value")
      }
      match parse_positive_int("print-every", view.to_owned()) {
        Ok(v) => print_every = v
        Err(msg) => return Err(msg)
      }
      i = i + 1
      continue
    }
    if arg == "--repeat" {
      if i + 1 >= args.length() {
        return Err("missing value for --repeat")
      }
      match parse_positive_int("repeat", args[i + 1]) {
        Ok(v) => repeat = v
        Err(msg) => return Err(msg)
      }
      i = i + 2
      continue
    }
    if arg.has_prefix("--repeat=") {
      let view = arg.sub(start=9) catch {
        _ => return Err("invalid --repeat value")
      }
      match parse_positive_int("repeat", view.to_owned()) {
        Ok(v) => repeat = v
        Err(msg) => return Err(msg)
      }
      i = i + 1
      continue
    }
    if arg == "--shard-meta" {
      if i + 1 >= args.length() {
        return Err("missing value for --shard-meta")
      }
      shard_meta = Some(args[i + 1])
      i = i + 2
      continue
    }
    if arg.has_prefix("--shard-meta=") {
      let view = arg.sub(start=13) catch {
        _ => return Err("invalid --shard-meta value")
      }
      shard_meta = Some(view.to_owned())
      i = i + 1
      continue
    }
    if arg == "--shard-max-shards" {
      if i + 1 >= args.length() {
        return Err("missing value for --shard-max-shards")
      }
      match parse_positive_int("shard-max-shards", args[i + 1]) {
        Ok(v) => shard_max_shards = Some(v)
        Err(msg) => return Err(msg)
      }
      i = i + 2
      continue
    }
    if arg.has_prefix("--shard-max-shards=") {
      let view = arg.sub(start=19) catch {
        _ => return Err("invalid --shard-max-shards value")
      }
      match parse_positive_int("shard-max-shards", view.to_owned()) {
        Ok(v) => shard_max_shards = Some(v)
        Err(msg) => return Err(msg)
      }
      i = i + 1
      continue
    }
    if arg == "--shard-max-tokens" {
      if i + 1 >= args.length() {
        return Err("missing value for --shard-max-tokens")
      }
      match parse_positive_int("shard-max-tokens", args[i + 1]) {
        Ok(v) => shard_max_tokens = Some(v)
        Err(msg) => return Err(msg)
      }
      i = i + 2
      continue
    }
    if arg.has_prefix("--shard-max-tokens=") {
      let view = arg.sub(start=19) catch {
        _ => return Err("invalid --shard-max-tokens value")
      }
      match parse_positive_int("shard-max-tokens", view.to_owned()) {
        Ok(v) => shard_max_tokens = Some(v)
        Err(msg) => return Err(msg)
      }
      i = i + 1
      continue
    }
    if arg == "--eval-every" {
      if i + 1 >= args.length() {
        return Err("missing value for --eval-every")
      }
      match parse_nonnegative_int("eval-every", args[i + 1]) {
        Ok(v) => eval_every = v
        Err(msg) => return Err(msg)
      }
      i = i + 2
      continue
    }
    if arg.has_prefix("--eval-every=") {
      let view = arg.sub(start=13) catch {
        _ => return Err("invalid --eval-every value")
      }
      match parse_nonnegative_int("eval-every", view.to_owned()) {
        Ok(v) => eval_every = v
        Err(msg) => return Err(msg)
      }
      i = i + 1
      continue
    }
    if arg == "--eval-steps" {
      if i + 1 >= args.length() {
        return Err("missing value for --eval-steps")
      }
      match parse_positive_int("eval-steps", args[i + 1]) {
        Ok(v) => eval_steps = v
        Err(msg) => return Err(msg)
      }
      i = i + 2
      continue
    }
    if arg.has_prefix("--eval-steps=") {
      let view = arg.sub(start=13) catch {
        _ => return Err("invalid --eval-steps value")
      }
      match parse_positive_int("eval-steps", view.to_owned()) {
        Ok(v) => eval_steps = v
        Err(msg) => return Err(msg)
      }
      i = i + 1
      continue
    }
    if arg == "--checkpoint-every" {
      if i + 1 >= args.length() {
        return Err("missing value for --checkpoint-every")
      }
      match parse_nonnegative_int("checkpoint-every", args[i + 1]) {
        Ok(v) => checkpoint_every = v
        Err(msg) => return Err(msg)
      }
      i = i + 2
      continue
    }
    if arg.has_prefix("--checkpoint-every=") {
      let view = arg.sub(start=19) catch {
        _ => return Err("invalid --checkpoint-every value")
      }
      match parse_nonnegative_int("checkpoint-every", view.to_owned()) {
        Ok(v) => checkpoint_every = v
        Err(msg) => return Err(msg)
      }
      i = i + 1
      continue
    }
    if arg == "--checkpoint-path" {
      if i + 1 >= args.length() {
        return Err("missing value for --checkpoint-path")
      }
      checkpoint_path = Some(args[i + 1])
      i = i + 2
      continue
    }
    if arg.has_prefix("--checkpoint-path=") {
      let view = arg.sub(start=18) catch {
        _ => return Err("invalid --checkpoint-path value")
      }
      checkpoint_path = Some(view.to_owned())
      i = i + 1
      continue
    }
    if arg == "--resume-checkpoint" {
      if i + 1 >= args.length() {
        return Err("missing value for --resume-checkpoint")
      }
      resume_checkpoint = Some(args[i + 1])
      i = i + 2
      continue
    }
    if arg.has_prefix("--resume-checkpoint=") {
      let view = arg.sub(start=20) catch {
        _ => return Err("invalid --resume-checkpoint value")
      }
      resume_checkpoint = Some(view.to_owned())
      i = i + 1
      continue
    }
    if arg == "--log-jsonl" {
      if i + 1 >= args.length() {
        return Err("missing value for --log-jsonl")
      }
      log_jsonl = Some(args[i + 1])
      i = i + 2
      continue
    }
    if arg.has_prefix("--log-jsonl=") {
      let view = arg.sub(start=12) catch {
        _ => return Err("invalid --log-jsonl value")
      }
      log_jsonl = Some(view.to_owned())
      i = i + 1
      continue
    }
    if arg == "--preview-prompt-ids" {
      if i + 1 >= args.length() {
        return Err("missing value for --preview-prompt-ids")
      }
      match parse_prompt_ids_csv(args[i + 1]) {
        Ok(v) => preview_prompt_ids = Some(v)
        Err(msg) => return Err(msg)
      }
      i = i + 2
      continue
    }
    if arg.has_prefix("--preview-prompt-ids=") {
      let view = arg.sub(start=21) catch {
        _ => return Err("invalid --preview-prompt-ids value")
      }
      match parse_prompt_ids_csv(view.to_owned()) {
        Ok(v) => preview_prompt_ids = Some(v)
        Err(msg) => return Err(msg)
      }
      i = i + 1
      continue
    }
    if arg == "--preview-prompt-text" {
      if i + 1 >= args.length() {
        return Err("missing value for --preview-prompt-text")
      }
      preview_prompt_text = Some(args[i + 1])
      i = i + 2
      continue
    }
    if arg.has_prefix("--preview-prompt-text=") {
      let view = arg.sub(start=22) catch {
        _ => return Err("invalid --preview-prompt-text value")
      }
      preview_prompt_text = Some(view.to_owned())
      i = i + 1
      continue
    }
    if arg == "--preview-new-tokens" {
      if i + 1 >= args.length() {
        return Err("missing value for --preview-new-tokens")
      }
      match parse_positive_int("preview-new-tokens", args[i + 1]) {
        Ok(v) => preview_new_tokens = v
        Err(msg) => return Err(msg)
      }
      i = i + 2
      continue
    }
    if arg.has_prefix("--preview-new-tokens=") {
      let view = arg.sub(start=21) catch {
        _ => return Err("invalid --preview-new-tokens value")
      }
      match parse_positive_int("preview-new-tokens", view.to_owned()) {
        Ok(v) => preview_new_tokens = v
        Err(msg) => return Err(msg)
      }
      i = i + 1
      continue
    }
    if arg == "--preview-temperature" {
      if i + 1 >= args.length() {
        return Err("missing value for --preview-temperature")
      }
      match parse_positive_float("preview-temperature", args[i + 1]) {
        Ok(v) => preview_temperature = Some(v)
        Err(msg) => return Err(msg)
      }
      i = i + 2
      continue
    }
    if arg.has_prefix("--preview-temperature=") {
      let view = arg.sub(start=22) catch {
        _ => return Err("invalid --preview-temperature value")
      }
      match parse_positive_float("preview-temperature", view.to_owned()) {
        Ok(v) => preview_temperature = Some(v)
        Err(msg) => return Err(msg)
      }
      i = i + 1
      continue
    }
    if arg == "--preview-seed" {
      if i + 1 >= args.length() {
        return Err("missing value for --preview-seed")
      }
      match parse_nonnegative_int("preview-seed", args[i + 1]) {
        Ok(v) => preview_seed = v
        Err(msg) => return Err(msg)
      }
      i = i + 2
      continue
    }
    if arg.has_prefix("--preview-seed=") {
      let view = arg.sub(start=15) catch {
        _ => return Err("invalid --preview-seed value")
      }
      match parse_nonnegative_int("preview-seed", view.to_owned()) {
        Ok(v) => preview_seed = v
        Err(msg) => return Err(msg)
      }
      i = i + 1
      continue
    }
    return Err("unknown option: " + arg)
  }
  let has_preview_prompt_ids = preview_prompt_ids is Some(_)
  let has_preview_prompt_text = preview_prompt_text is Some(_)
  let preview_mode = has_preview_prompt_ids || has_preview_prompt_text
  if shard_meta is None {
    match shard_max_shards {
      Some(_) => return Err("--shard-max-shards requires --shard-meta")
      None => ()
    }
    match shard_max_tokens {
      Some(_) => return Err("--shard-max-tokens requires --shard-meta")
      None => ()
    }
  }
  if sweep {
    match long_steps {
      Some(_) => return Err("--sweep and --long-steps cannot be used together")
      None => ()
    }
  }
  match long_steps {
    Some(_) => {
      if warmup != 0 {
        return Err("--warmup must be 0 when --long-steps is enabled")
      }
      if checkpoint_every > 0 && checkpoint_path is None {
        return Err("--checkpoint-every requires --checkpoint-path")
      }
    }
    None =>
      if !preview_mode &&
        (
          eval_every > 0 ||
          checkpoint_every > 0 ||
          checkpoint_path is Some(_) ||
          resume_checkpoint is Some(_) ||
          log_jsonl is Some(_)
        ) {
        return Err("--eval/--checkpoint options require --long-steps")
      }
  }
  if preview_mode {
    if has_preview_prompt_ids && has_preview_prompt_text {
      return Err(
        "--preview-prompt-ids and --preview-prompt-text are mutually exclusive",
      )
    }
    if resume_checkpoint is None {
      if has_preview_prompt_ids {
        return Err("--preview-prompt-ids requires --resume-checkpoint")
      } else {
        return Err("--preview-prompt-text requires --resume-checkpoint")
      }
    }
    if long_steps is Some(_) {
      return Err("--preview mode cannot be used with --long-steps")
    }
    if sweep {
      return Err("--preview mode cannot be used with --sweep")
    }
    if eval_every > 0 ||
      checkpoint_every > 0 ||
      checkpoint_path is Some(_) ||
      log_jsonl is Some(_) {
      return Err(
        "--preview mode does not support --eval/--checkpoint/--log-jsonl options",
      )
    }
    if has_preview_prompt_text && shard_meta is Some(_) {
      return Err(
        "--preview-prompt-text currently requires default corpus (no --shard-meta)",
      )
    }
  }
  Ok({
    steps,
    long_steps,
    warmup,
    batch_size,
    seq_len,
    d_model,
    num_heads,
    num_layers,
    d_ff,
    lr,
    seed,
    print_every,
    repeat,
    sweep,
    adamw,
    shard_meta,
    shard_max_shards,
    shard_max_tokens,
    eval_every,
    eval_steps,
    checkpoint_every,
    checkpoint_path,
    resume_checkpoint,
    log_jsonl,
    preview_prompt_ids,
    preview_prompt_text,
    preview_new_tokens,
    preview_temperature,
    preview_seed,
  })
}

///|
fn make_default_corpus(repeat : Int32) -> String {
  let base = "To be, or not to be, that is the question.\n"
  let mut out = ""
  for _i = 0; _i < repeat; _i = _i + 1 {
    out = out + base
  }
  out
}

///|
#derive(Show, Eq)
struct BenchCorpus {
  all_ids : Array[Int32]
  vocab : Int32
  source : String
}

///|
async fn load_bench_corpus(cfg : BenchArgs) -> Result[BenchCorpus, String] {
  match cfg.shard_meta {
    Some(meta_path) => {
      let meta = match load_token_shards_meta(meta_path) {
        Ok(v) => v
        Err(msg) => return Err(msg)
      }
      if meta.n_vocab <= 0 {
        return Err("invalid n_vocab in shard meta: " + meta.n_vocab.to_string())
      }
      let ids = match
        load_token_ids_from_shards(
          meta,
          cfg.shard_max_shards,
          cfg.shard_max_tokens,
        ) {
        Ok(v) => v
        Err(msg) => return Err(msg)
      }
      if ids.length() == 0 {
        return Err("no token ids loaded from shards")
      }
      Ok({
        all_ids: ids,
        vocab: meta.n_vocab,
        source: "shards(" + meta_path + ")",
      })
    }
    None => {
      let text = make_default_corpus(cfg.repeat)
      let tokenizer = @tensor.char_tokenizer_from_text(text)
      let ids = tokenizer.encode(text)
      if ids.length() == 0 {
        return Err("default corpus produced zero tokens")
      }
      Ok({
        all_ids: ids,
        vocab: tokenizer.vocab_size(),
        source: "default-corpus",
      })
    }
  }
}

///|
async fn resolve_preview_vocab(
  cfg : BenchArgs,
) -> Result[(Int32, String), String] {
  match cfg.shard_meta {
    Some(meta_path) => {
      let meta = match load_token_shards_meta(meta_path) {
        Ok(v) => v
        Err(msg) => return Err(msg)
      }
      if meta.n_vocab <= 0 {
        return Err("invalid n_vocab in shard meta: " + meta.n_vocab.to_string())
      }
      Ok((meta.n_vocab, "shards(" + meta_path + ")"))
    }
    None => {
      let text = make_default_corpus(cfg.repeat)
      let tokenizer = @tensor.char_tokenizer_from_text(text)
      Ok((tokenizer.vocab_size(), "default-corpus"))
    }
  }
}

///|
fn ns_to_ms(ns : UInt64) -> Float {
  Float::from_uint64(ns) / Float::from_int(1000000)
}

///|
fn checkpoint_dirname(path : String) -> String {
  match path.rev_find("/") {
    Some(i) => if i == 0 { "/" } else { path.unsafe_substring(start=0, end=i) }
    None => "."
  }
}

///|
fn zero_pad_step(step : Int32) -> String {
  let safe = if step < 0 { 0 } else { step }
  let s = safe.to_string()
  let mut out = ""
  for _i = s.length(); _i < 8; _i = _i + 1 {
    out = out + "0"
  }
  out + s
}

///|
fn checkpoint_path_with_step(path : String, step : Int32) -> String {
  let suffix = ".step-" + zero_pad_step(step)
  let slash = path.rev_find("/")
  let dot = path.rev_find(".")
  let has_ext = match dot {
    Some(di) =>
      match slash {
        Some(si) => di > si
        None => di > 0
      }
    None => false
  }
  if !has_ext {
    return path + suffix
  }
  match dot {
    Some(di) => {
      let head = path.unsafe_substring(start=0, end=di)
      let tail = path.unsafe_substring(start=di, end=path.length())
      head + suffix + tail
    }
    None => path + suffix
  }
}

///|
fn ascii_bytes(text : String) -> Bytes {
  let out : Array[Byte] = []
  for c in text {
    out.push(c.to_int().to_byte())
  }
  Bytes::from_array(out)
}

///|
fn jsonl_step_event_line(
  step : Int32,
  loss : Float,
  ppl : Float,
  step_ms : Float,
  tok_per_sec : Float,
) -> String {
  Json::object({
    "kind": Json::string("step"),
    "step": Json::number(step.to_double()),
    "loss": Json::number(loss.to_double()),
    "ppl": Json::number(ppl.to_double()),
    "step_ms": Json::number(step_ms.to_double()),
    "tok_per_sec": Json::number(tok_per_sec.to_double()),
  }).stringify()
}

///|
fn jsonl_eval_event_line(step : Int32, loss : Float, ppl : Float) -> String {
  Json::object({
    "kind": Json::string("eval"),
    "step": Json::number(step.to_double()),
    "loss": Json::number(loss.to_double()),
    "ppl": Json::number(ppl.to_double()),
  }).stringify()
}

///|
fn jsonl_checkpoint_event_line(
  step : Int32,
  latest_path : String,
  step_path : String,
) -> String {
  Json::object({
    "kind": Json::string("checkpoint"),
    "step": Json::number(step.to_double()),
    "latest_path": Json::string(latest_path),
    "step_path": Json::string(step_path),
  }).stringify()
}

///|
fn tail_ids(ids : Array[Int32], start : Int32) -> Array[Int32] {
  let out : Array[Int32] = []
  if start < 0 || start >= ids.length() {
    return out
  }
  for i = start; i < ids.length(); i = i + 1 {
    out.push(ids[i])
  }
  out
}

///|
fn ids_to_json(ids : Array[Int32]) -> Json {
  let arr : Array[Json] = []
  for i = 0; i < ids.length(); i = i + 1 {
    arr.push(Json::number(ids[i].to_double()))
  }
  Json::array(arr)
}

///|
async fn append_jsonl(path : String, line : String) -> Result[Unit, String] {
  let exists_result = Ok(@afs.exists(path)) catch { error => Err(error) }
  let old = match exists_result {
    Ok(true) => {
      let read_result = Ok(@afs.read_file(path)) catch { error => Err(error) }
      match read_result {
        Ok(v) => v.binary()
        Err(err) => return Err("jsonl read error: " + err.to_string())
      }
    }
    Ok(false) => Bytes::new(0)
    Err(err) => return Err("jsonl exists error: " + err.to_string())
  }
  let data = old + ascii_bytes(line + "\n")
  let write_result = Ok(@afs.write_file(path, data, permission=0o644)) catch {
    error => Err(error)
  }
  match write_result {
    Ok(_) => Ok(())
    Err(err) => Err("jsonl write error: " + err.to_string())
  }
}

///|
async fn write_bytes_file(path : String, data : Bytes) -> Result[Unit, String] {
  let write_result = Ok(@afs.write_file(path, data, permission=0o644)) catch {
    error => Err(error)
  }
  match write_result {
    Ok(_) => Ok(())
    Err(err) => Err("write error: " + err.to_string())
  }
}

///|
fn split_train_eval_ids(
  all_ids : Array[Int32],
  seq_len : Int32,
) -> (Array[Int32], Array[Int32]) {
  let min_tokens = seq_len + 1
  if all_ids.length() <= min_tokens * 2 {
    return (all_ids, all_ids)
  }
  let mut eval_tokens = all_ids.length() / 20
  if eval_tokens < min_tokens {
    eval_tokens = min_tokens
  }
  if eval_tokens > all_ids.length() - min_tokens {
    eval_tokens = all_ids.length() - min_tokens
  }
  let train_len = all_ids.length() - eval_tokens
  let train_ids : Array[Int32] = []
  let eval_ids : Array[Int32] = []
  for i = 0; i < train_len; i = i + 1 {
    train_ids.push(all_ids[i])
  }
  for i = train_len; i < all_ids.length(); i = i + 1 {
    eval_ids.push(all_ids[i])
  }
  (train_ids, eval_ids)
}

///|
async fn write_checkpoint(
  path : String,
  config : @tensor.TransformerConfig,
  params : @tensor.TransformerParams,
  adamw_state : @tensor.TransformerAdamwState?,
  step : Int32,
) -> Result[String, String] {
  let dir = checkpoint_dirname(path)
  if dir != "." {
    let exists_result = Ok(@afs.exists(dir)) catch { error => Err(error) }
    match exists_result {
      Ok(true) => ()
      Ok(false) => {
        let mkdir_result = Ok(@afs.mkdir(dir, permission=0o755, recursive=true)) catch {
          error => Err(error)
        }
        match mkdir_result {
          Ok(_) => ()
          Err(err) => return Err("mkdir error: " + err.to_string())
        }
      }
      Err(err) => return Err("exists error: " + err.to_string())
    }
  }
  let bytes = @tensor.transformer_lm_checkpoint_to_bytes(
    config, params, adamw_state, step,
  )
  let version_path = checkpoint_path_with_step(path, step)
  match write_bytes_file(version_path, bytes) {
    Ok(_) => ()
    Err(msg) => return Err("checkpoint write error: " + msg)
  }
  match write_bytes_file(path, bytes) {
    Ok(_) => Ok(version_path)
    Err(msg) => Err("checkpoint write error: " + msg)
  }
}

///|
async fn read_checkpoint(
  path : String,
  config : @tensor.TransformerConfig,
) -> Result[@tensor.TransformerLmCheckpoint, String] {
  let read_result = Ok(@afs.read_file(path)) catch { error => Err(error) }
  let data = match read_result {
    Ok(v) => v
    Err(err) => return Err("checkpoint read error: " + err.to_string())
  }
  @tensor.transformer_lm_checkpoint_from_bytes(config, data.binary())
}

///|
async fn run_preview(cfg : BenchArgs) -> Unit {
  let checkpoint_path = match cfg.resume_checkpoint {
    Some(v) => v
    None => {
      println("error: --resume-checkpoint is required in preview mode")
      return
    }
  }
  let (vocab, source) = match resolve_preview_vocab(cfg) {
    Ok(v) => v
    Err(msg) => {
      println("error: " + msg)
      return
    }
  }
  let tokenizer = match cfg.shard_meta {
    Some(_) => None
    None =>
      Some(@tensor.char_tokenizer_from_text(make_default_corpus(cfg.repeat)))
  }
  let prompt_ids = match cfg.preview_prompt_ids {
    Some(v) => v
    None =>
      match cfg.preview_prompt_text {
        Some(text) =>
          match tokenizer {
            Some(tok) => tok.encode(text)
            None => {
              println(
                "error: --preview-prompt-text requires default corpus tokenizer",
              )
              return
            }
          }
        None => {
          println(
            "error: --preview-prompt-ids or --preview-prompt-text is required in preview mode",
          )
          return
        }
      }
  }
  if prompt_ids.length() == 0 {
    println("error: prompt produced zero token ids")
    return
  }
  let config = @tensor.transformer_config(
    vocab,
    cfg.d_model,
    cfg.num_heads,
    cfg.num_layers,
    cfg.d_ff,
    cfg.seq_len,
  ).unwrap()
  if prompt_ids.length() >= config.max_seq_len {
    println(
      "error: prompt length must be < seq-len (" +
      config.max_seq_len.to_string() +
      ")",
    )
    return
  }
  let restored = match read_checkpoint(checkpoint_path, config) {
    Ok(v) => v
    Err(msg) => {
      println("error: failed to load checkpoint: " + msg)
      return
    }
  }
  let generated = match cfg.preview_temperature {
    Some(temp) =>
      @tensor.generate_with_temperature(
        restored.params,
        config,
        prompt_ids,
        cfg.preview_new_tokens,
        temp,
        cfg.preview_seed,
      )
    None =>
      @tensor.generate_greedy(
        restored.params,
        config,
        prompt_ids,
        cfg.preview_new_tokens,
      )
  }
  let output_ids = match generated {
    Ok(v) => v
    Err(msg) => {
      println("error: generation failed: " + msg)
      return
    }
  }
  let new_ids = tail_ids(output_ids, prompt_ids.length())
  println("=== Transformer Preview ===")
  println("checkpoint=" + checkpoint_path)
  println("source=" + source)
  println("prompt_ids=" + @debug.to_string(prompt_ids))
  println("output_ids=" + @debug.to_string(output_ids))
  println("new_ids=" + @debug.to_string(new_ids))
  match tokenizer {
    Some(tokenizer) => {
      println("prompt_text=" + tokenizer.decode(prompt_ids))
      println("output_text=" + tokenizer.decode(output_ids))
      println("new_text=" + tokenizer.decode(new_ids))
    }
    None => ()
  }
  let payload = Json::object({
    "kind": Json::string("preview"),
    "checkpoint": Json::string(checkpoint_path),
    "source": Json::string(source),
    "prompt_ids": ids_to_json(prompt_ids),
    "output_ids": ids_to_json(output_ids),
    "new_ids": ids_to_json(new_ids),
  })
  println("preview_json=" + payload.stringify())
}

///|
fn clamp_batch(
  batch_size : Int32,
  ids : Array[Int32],
  seq_len : Int32,
) -> Int32 {
  let windows = ids.length() - seq_len
  if windows <= 0 {
    0
  } else if batch_size > windows {
    windows
  } else {
    batch_size
  }
}

///|
async fn run_long_train(cfg : BenchArgs) -> Unit {
  let total_steps = match cfg.long_steps {
    Some(v) => v
    None => {
      println("error: --long-steps is required")
      return
    }
  }
  let corpus = match load_bench_corpus(cfg) {
    Ok(v) => v
    Err(msg) => {
      println("error: " + msg)
      return
    }
  }
  let config = @tensor.transformer_config(
    corpus.vocab,
    cfg.d_model,
    cfg.num_heads,
    cfg.num_layers,
    cfg.d_ff,
    cfg.seq_len,
  ).unwrap()
  let (train_ids, eval_ids) = split_train_eval_ids(corpus.all_ids, cfg.seq_len)
  let effective_batch = clamp_batch(cfg.batch_size, train_ids, cfg.seq_len)
  if effective_batch <= 0 {
    println("dataset is too short for seq_len=" + cfg.seq_len.to_string())
    return
  }
  let (params, adamw_state, start_step) = match cfg.resume_checkpoint {
    Some(path) => {
      let restored = match read_checkpoint(path, config) {
        Ok(v) => v
        Err(msg) => {
          println("error: failed to resume checkpoint: " + msg)
          return
        }
      }
      let restored_state = match restored.adamw_state {
        Some(s) => s
        None => @tensor.transformer_zero_adamw_state(config)
      }
      println(
        "resume: step=" + restored.global_step.to_string() + " path=" + path,
      )
      (restored.params, restored_state, restored.global_step)
    }
    None =>
      (
        @tensor.transformer_init_params(config, cfg.seed),
        @tensor.transformer_zero_adamw_state(config),
        0,
      )
  }
  let grads = @tensor.transformer_zero_grads(config)
  let mut global_step = start_step
  let mut total_ns = 0UL
  let mut total_loss = Float::from_int(0)
  let mut total_ppl = Float::from_int(0)
  let mut measured_steps = 0
  let mut last_checkpoint_step = -1
  println("=== Transformer LM Long Train ===")
  println(
    "data=" +
    corpus.source +
    " train_tokens=" +
    train_ids.length().to_string() +
    " eval_tokens=" +
    eval_ids.length().to_string(),
  )
  println(
    "target_steps=" +
    total_steps.to_string() +
    " chunk_steps=" +
    cfg.steps.to_string() +
    " batch_size=" +
    effective_batch.to_string() +
    " seq_len=" +
    cfg.seq_len.to_string(),
  )
  let optim = if cfg.adamw { "adamw" } else { "sgd" }
  println("optim=" + optim + " lr=" + cfg.lr.to_string())
  while global_step < total_steps {
    let remaining = total_steps - global_step
    let run_steps = if remaining < cfg.steps { remaining } else { cfg.steps }
    let metrics = if cfg.adamw {
      @tensor.transformer_train_lm_profile_steps_ids_inplace_adamw(
        train_ids,
        params,
        grads,
        adamw_state,
        config,
        0,
        run_steps,
        effective_batch,
        cfg.lr,
        global_step,
      )
    } else {
      @tensor.transformer_train_lm_profile_steps_ids_inplace(
        train_ids,
        params,
        grads,
        config,
        0,
        run_steps,
        effective_batch,
        cfg.lr,
        global_step,
      )
    }
    if metrics.length() == 0 {
      println("stopped: no training metrics returned")
      break
    }
    for i = 0; i < metrics.length(); i = i + 1 {
      let m = metrics[i]
      let step = global_step + i + 1
      let tok_per_step = effective_batch * cfg.seq_len
      let step_tps = if m.step_ns > 0UL {
        Float::from_int(tok_per_step) *
        Float::from_int(1000000000) /
        Float::from_uint64(m.step_ns)
      } else {
        Float::from_int(0)
      }
      let step_ms = ns_to_ms(m.step_ns)
      total_ns = total_ns + m.step_ns
      total_loss = total_loss + m.loss
      total_ppl = total_ppl + m.perplexity
      measured_steps = measured_steps + 1
      match cfg.log_jsonl {
        Some(log_path) => {
          let line = jsonl_step_event_line(
            step,
            m.loss,
            m.perplexity,
            step_ms,
            step_tps,
          )
          let write_log = append_jsonl(log_path, line)
          match write_log {
            Ok(_) => ()
            Err(msg) => println("jsonl error: " + msg)
          }
        }
        None => ()
      }
      if step % cfg.print_every == 0 || step == total_steps {
        println(
          "step " +
          step.to_string() +
          "/" +
          total_steps.to_string() +
          ": loss=" +
          m.loss.to_string() +
          " ppl=" +
          m.perplexity.to_string() +
          " step_ms=" +
          step_ms.to_string() +
          " tok/s=" +
          step_tps.to_string(),
        )
      }
      if cfg.eval_every > 0 && step % cfg.eval_every == 0 {
        let (eval_loss, eval_ppl) = @tensor.transformer_eval_lm_ids(
          eval_ids,
          params,
          config,
          cfg.eval_steps,
          effective_batch,
          step,
        )
        println(
          "eval step " +
          step.to_string() +
          ": loss=" +
          eval_loss.to_string() +
          " ppl=" +
          eval_ppl.to_string(),
        )
        match cfg.log_jsonl {
          Some(log_path) => {
            let line = jsonl_eval_event_line(step, eval_loss, eval_ppl)
            let write_log = append_jsonl(log_path, line)
            match write_log {
              Ok(_) => ()
              Err(msg) => println("jsonl error: " + msg)
            }
          }
          None => ()
        }
      }
      if cfg.checkpoint_every > 0 && step % cfg.checkpoint_every == 0 {
        match cfg.checkpoint_path {
          Some(path) => {
            let state_opt = if cfg.adamw { Some(adamw_state) } else { None }
            let save = write_checkpoint(path, config, params, state_opt, step)
            match save {
              Ok(version_path) => {
                println(
                  "checkpoint saved: step=" +
                  step.to_string() +
                  " path=" +
                  version_path,
                )
                match cfg.log_jsonl {
                  Some(log_path) => {
                    let line = jsonl_checkpoint_event_line(
                      step, path, version_path,
                    )
                    let write_log = append_jsonl(log_path, line)
                    match write_log {
                      Ok(_) => ()
                      Err(msg) => println("jsonl error: " + msg)
                    }
                  }
                  None => ()
                }
                last_checkpoint_step = step
              }
              Err(msg) => println("checkpoint error: " + msg)
            }
          }
          None => ()
        }
      }
    }
    global_step = global_step + metrics.length()
  }
  if measured_steps > 0 {
    let n = Float::from_int(measured_steps)
    println("summary:")
    println("  avg_step_ms=" + (ns_to_ms(total_ns) / n).to_string())
    println("  avg_loss=" + (total_loss / n).to_string())
    println("  avg_ppl=" + (total_ppl / n).to_string())
  }
  match cfg.checkpoint_path {
    Some(path) =>
      if global_step != last_checkpoint_step {
        let state_opt = if cfg.adamw { Some(adamw_state) } else { None }
        let save = write_checkpoint(
          path, config, params, state_opt, global_step,
        )
        match save {
          Ok(version_path) => {
            println(
              "checkpoint saved: final step=" +
              global_step.to_string() +
              " path=" +
              version_path,
            )
            match cfg.log_jsonl {
              Some(log_path) => {
                let line = jsonl_checkpoint_event_line(
                  global_step, path, version_path,
                )
                let write_log = append_jsonl(log_path, line)
                match write_log {
                  Ok(_) => ()
                  Err(msg) => println("jsonl error: " + msg)
                }
              }
              None => ()
            }
          }
          Err(msg) => println("checkpoint error: " + msg)
        }
      } else {
        println(
          "checkpoint already saved at final step=" + global_step.to_string(),
        )
      }
    None => ()
  }
}

///|
async fn run_bench(cfg : BenchArgs) -> Unit {
  let corpus = match load_bench_corpus(cfg) {
    Ok(v) => v
    Err(msg) => {
      println("error: " + msg)
      return
    }
  }
  let windows = corpus.all_ids.length() - cfg.seq_len
  if windows <= 0 {
    println(
      "dataset is too short for seq_len=" +
      cfg.seq_len.to_string() +
      " tokens=" +
      corpus.all_ids.length().to_string(),
    )
    return
  }
  let effective_batch = if cfg.batch_size > windows {
    windows
  } else {
    cfg.batch_size
  }
  let config = @tensor.transformer_config(
    corpus.vocab,
    cfg.d_model,
    cfg.num_heads,
    cfg.num_layers,
    cfg.d_ff,
    cfg.seq_len,
  ).unwrap()
  let metrics = if cfg.adamw {
    @tensor.transformer_train_lm_profile_steps_ids_adamw(
      corpus.all_ids,
      config,
      cfg.warmup,
      cfg.steps,
      effective_batch,
      cfg.lr,
      cfg.seed,
    )
  } else {
    @tensor.transformer_train_lm_profile_steps_ids(
      corpus.all_ids,
      config,
      cfg.warmup,
      cfg.steps,
      effective_batch,
      cfg.lr,
      cfg.seed,
    )
  }
  if metrics.length() == 0 {
    println("no measured steps")
    return
  }
  println("=== Transformer LM Benchmark ===")
  println(
    "data=" + corpus.source + " tokens=" + corpus.all_ids.length().to_string(),
  )
  println(
    "steps=" +
    cfg.steps.to_string() +
    " warmup=" +
    cfg.warmup.to_string() +
    " batch_size=" +
    effective_batch.to_string() +
    " seq_len=" +
    cfg.seq_len.to_string(),
  )
  println(
    "d_model=" +
    cfg.d_model.to_string() +
    " heads=" +
    cfg.num_heads.to_string() +
    " layers=" +
    cfg.num_layers.to_string() +
    " d_ff=" +
    cfg.d_ff.to_string() +
    " vocab=" +
    corpus.vocab.to_string(),
  )
  let optim = if cfg.adamw { "adamw" } else { "sgd" }
  println(
    "lr=" +
    cfg.lr.to_string() +
    " seed=" +
    cfg.seed.to_string() +
    " optim=" +
    optim,
  )
  println("")
  let mut total_ns = 0UL
  let mut total_loss = Float::from_int(0)
  let mut total_ppl = Float::from_int(0)
  let tokens_per_step = effective_batch * cfg.seq_len
  for i = 0; i < metrics.length(); i = i + 1 {
    let m = metrics[i]
    total_ns = total_ns + m.step_ns
    total_loss = total_loss + m.loss
    total_ppl = total_ppl + m.perplexity
    if (i + 1) % cfg.print_every == 0 || i + 1 == metrics.length() {
      let step_tps = if m.step_ns > 0UL {
        Float::from_int(tokens_per_step) *
        Float::from_int(1000000000) /
        Float::from_uint64(m.step_ns)
      } else {
        Float::from_int(0)
      }
      println(
        "step " +
        (i + 1).to_string() +
        "/" +
        metrics.length().to_string() +
        ": loss=" +
        m.loss.to_string() +
        " ppl=" +
        m.perplexity.to_string() +
        " step_ms=" +
        ns_to_ms(m.step_ns).to_string() +
        " tok/s=" +
        step_tps.to_string(),
      )
    }
  }
  let n = Float::from_int(metrics.length())
  let avg_ms = ns_to_ms(total_ns) / n
  let avg_loss = total_loss / n
  let avg_ppl = total_ppl / n
  let overall_tps = if total_ns > 0UL {
    Float::from_int(tokens_per_step * metrics.length()) *
    Float::from_int(1000000000) /
    Float::from_uint64(total_ns)
  } else {
    Float::from_int(0)
  }
  println("")
  println("summary:")
  println("  avg_step_ms=" + avg_ms.to_string())
  println("  avg_loss=" + avg_loss.to_string())
  println("  avg_ppl=" + avg_ppl.to_string())
  println("  avg_tok/s=" + overall_tps.to_string())
}

///|
async fn run_sweep(cfg : BenchArgs) -> Unit {
  let corpus = match load_bench_corpus(cfg) {
    Ok(v) => v
    Err(msg) => {
      println("error: " + msg)
      return
    }
  }
  let seq_opts = [16, 32, 64]
  let head_opts = [2, 4, 8]
  let layer_opts = [1, 2, 4]
  println("=== Transformer LM Sweep ===")
  println(
    "data=" + corpus.source + " tokens=" + corpus.all_ids.length().to_string(),
  )
  println(
    "steps=" +
    cfg.steps.to_string() +
    " warmup=" +
    cfg.warmup.to_string() +
    " batch_size=" +
    cfg.batch_size.to_string() +
    " d_model=" +
    cfg.d_model.to_string() +
    " d_ff=" +
    cfg.d_ff.to_string(),
  )
  println("seq\theads\tlayers\tavg_step_ms\tavg_loss\tavg_ppl\tavg_tok/s")
  for si = 0; si < seq_opts.length(); si = si + 1 {
    let seq = seq_opts[si]
    let windows = corpus.all_ids.length() - seq
    if windows <= 0 {
      continue
    }
    let effective_batch = if cfg.batch_size > windows {
      windows
    } else {
      cfg.batch_size
    }
    for hi = 0; hi < head_opts.length(); hi = hi + 1 {
      let heads = head_opts[hi]
      if cfg.d_model % heads != 0 {
        continue
      }
      for li = 0; li < layer_opts.length(); li = li + 1 {
        let layers = layer_opts[li]
        let config = @tensor.transformer_config(
          corpus.vocab,
          cfg.d_model,
          heads,
          layers,
          cfg.d_ff,
          seq,
        ).unwrap()
        let metrics = if cfg.adamw {
          @tensor.transformer_train_lm_profile_steps_ids_adamw(
            corpus.all_ids,
            config,
            cfg.warmup,
            cfg.steps,
            effective_batch,
            cfg.lr,
            cfg.seed,
          )
        } else {
          @tensor.transformer_train_lm_profile_steps_ids(
            corpus.all_ids,
            config,
            cfg.warmup,
            cfg.steps,
            effective_batch,
            cfg.lr,
            cfg.seed,
          )
        }
        if metrics.length() == 0 {
          continue
        }
        let mut total_ns = 0UL
        let mut total_loss = Float::from_int(0)
        let mut total_ppl = Float::from_int(0)
        for i = 0; i < metrics.length(); i = i + 1 {
          total_ns = total_ns + metrics[i].step_ns
          total_loss = total_loss + metrics[i].loss
          total_ppl = total_ppl + metrics[i].perplexity
        }
        let n = Float::from_int(metrics.length())
        let avg_ms = ns_to_ms(total_ns) / n
        let avg_loss = total_loss / n
        let avg_ppl = total_ppl / n
        let avg_tps = if total_ns > 0UL {
          Float::from_int(effective_batch * seq * metrics.length()) *
          Float::from_int(1000000000) /
          Float::from_uint64(total_ns)
        } else {
          Float::from_int(0)
        }
        println(
          seq.to_string() +
          "\t" +
          heads.to_string() +
          "\t" +
          layers.to_string() +
          "\t" +
          avg_ms.to_string() +
          "\t" +
          avg_loss.to_string() +
          "\t" +
          avg_ppl.to_string() +
          "\t" +
          avg_tps.to_string(),
        )
      }
    }
  }
}

///|
fn main {
  @async.run_async_main(bench_main)
}

///|
async fn bench_main() -> Unit {
  let args = @env.args()
  let program = if args.length() > 0 { args[0] } else { "transformer-bench" }
  let cfg = match parse_args(args) {
    Ok(v) => v
    Err(msg) => {
      if msg != "help" {
        println("error: " + msg)
      }
      print_usage(program)
      return
    }
  }
  let preview_mode = cfg.preview_prompt_ids is Some(_) ||
    cfg.preview_prompt_text is Some(_)
  if preview_mode {
    run_preview(cfg)
    return
  }
  match cfg.long_steps {
    Some(_) => run_long_train(cfg)
    None => if cfg.sweep { run_sweep(cfg) } else { run_bench(cfg) }
  }
}
