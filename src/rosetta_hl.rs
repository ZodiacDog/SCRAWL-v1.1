//! Higher-Level ROSETTA Source Layer (v1.6)
//!
//! Adds named variables (`let`), functions (`fn` / `return`), structured
//! `if / else` blocks, `while` and `for` loops, and `module` / `import`
//! namespaces on top of canonical ROSETTA.
//!
//! Everything lowers deterministically to canonical labeled ROSETTA and then
//! to standard SYNAPSE bytes. Existing canonical `.rosetta` and `.scrawl`
//! programs bypass this pass completely and compile to the exact same bytes.
//!
//! Register allocation convention in HL mode:
//! - `R0..R25`: allocated to user scalar variables & function parameters/results
//! - `R26..R29`: compiler scratch temporaries
//! - `R30`: pub/sub & watchpoint handler message register
//! - `R31`: reserved
//! - `TR0..TR63`: allocated to `tensor` variables
//! - `CR0..CR15`: allocated to `cr` (identity context) variables
//!
//! ML Innovations Research Lab · Michael L. McKnight (ML) · Pheba, Mississippi · 2026
//! Contributor: Korg (AI assistant, Grok Bot)

use std::collections::HashMap;
use std::path::Path;

use crate::rosetta::CompileError;

const TMP_A: u8 = 26;
const TMP_B: u8 = 27;
const TMP_C: u8 = 28;
const TMP_COND: u8 = 29;
const MAX_USER_R: u8 = 25;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VarKind {
    Int,
    Float,
    Tensor,
    Cr,
}

#[derive(Debug, Clone)]
struct VarInfo {
    kind: VarKind,
    reg: u8,
}

#[derive(Debug, Clone)]
struct FnDef {
    label: String,
    params: Vec<String>,
    param_regs: Vec<u8>,
    ret_reg: u8,
    body: Vec<(usize, String)>,
}

/// Returns true if `source` uses higher-level ROSETTA constructs.
/// Canonical ROSETTA programs return false and bypass the HL pass untouched.
pub fn is_hl_source(source: &str) -> bool {
    for raw in source.lines() {
        let line = strip_comment(raw).trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with("let ")
            || line.starts_with("fn ")
            || line.starts_with("while ")
            || line.starts_with("for ")
            || line.starts_with("module ")
            || line.starts_with("import ")
            || (line.starts_with("if ") && line.contains('{'))
            || line == "}"
            || line.starts_with("} else")
        {
            return true;
        }
    }
    false
}

fn strip_comment(line: &str) -> &str {
    let mut in_str = false;
    let bytes = line.as_bytes();
    for i in 0..bytes.len() {
        match bytes[i] {
            b'"' => in_str = !in_str,
            b'#' if !in_str => return &line[..i],
            b'/' if !in_str && i + 1 < bytes.len() && bytes[i + 1] == b'/' => return &line[..i],
            _ => {}
        }
    }
    line
}

fn err(line: usize, text: &str, msg: impl Into<String>) -> CompileError {
    CompileError {
        line,
        text: text.to_string(),
        message: msg.into(),
    }
}

struct Lowerer {
    vars: HashMap<String, VarInfo>,
    next_r: u8,
    next_tr: u8,
    next_cr: u8,
    next_label: usize,
    functions: HashMap<String, FnDef>,
    modules: HashMap<String, String>,
    base_dir: Option<String>,
    out: Vec<String>,
    current_fn_ret: Option<u8>,
}

impl Lowerer {
    fn new(modules: HashMap<String, String>, base_dir: Option<String>) -> Self {
        Self {
            vars: HashMap::new(),
            next_r: 0,
            next_tr: 0,
            next_cr: 0,
            next_label: 0,
            functions: HashMap::new(),
            modules,
            base_dir,
            out: Vec::new(),
            current_fn_ret: None,
        }
    }

    fn fresh_label(&mut self, prefix: &str) -> String {
        let id = self.next_label;
        self.next_label += 1;
        format!("__hl_{}_{}", prefix, id)
    }

    fn alloc_r(&mut self, line: usize, text: &str) -> Result<u8, CompileError> {
        if self.next_r > MAX_USER_R {
            return Err(err(line, text, "out of scalar registers (R0-R25) in higher-level ROSETTA"));
        }
        let r = self.next_r;
        self.next_r += 1;
        Ok(r)
    }

    fn alloc_tr(&mut self, line: usize, text: &str) -> Result<u8, CompileError> {
        if self.next_tr >= 64 {
            return Err(err(line, text, "out of tensor registers (TR0-TR63)"));
        }
        let r = self.next_tr;
        self.next_tr += 1;
        Ok(r)
    }

    fn alloc_cr(&mut self, line: usize, text: &str) -> Result<u8, CompileError> {
        if self.next_cr >= 16 {
            return Err(err(line, text, "out of context registers (CR0-CR15)"));
        }
        let r = self.next_cr;
        self.next_cr += 1;
        Ok(r)
    }

    fn emit(&mut self, s: impl Into<String>) {
        self.out.push(s.into());
    }

    fn emit_load_int(&mut self, reg: u8, val: i64) {
        self.emit(format!("R{} = scalar.fload({}.0)", reg, val));
        self.emit(format!("R{} = scalar.f2i(R{})", reg, reg));
    }

    fn emit_load_float(&mut self, reg: u8, val: f64) {
        let lit = if val.fract() == 0.0 && val.is_finite() {
            format!("{:.1}", val)
        } else {
            format!("{}", val)
        };
        self.emit(format!("R{} = scalar.fload({})", reg, lit));
    }

    /// Replace standalone variable identifiers with their allocated register names (R/TR/CR),
    /// leaving quoted strings and dotted member names untouched.
    fn subst_vars(&self, text: &str) -> String {
        let chars: Vec<char> = text.chars().collect();
        let mut res = String::with_capacity(text.len());
        let mut i = 0;
        let mut in_str = false;
        while i < chars.len() {
            let c = chars[i];
            if c == '"' {
                in_str = !in_str;
                res.push(c);
                i += 1;
                continue;
            }
            if !in_str && (c.is_ascii_alphabetic() || c == '_') {
                let start = i;
                while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                    i += 1;
                }
                let word: String = chars[start..i].iter().collect();
                let prev_is_dot = start > 0 && chars[start - 1] == '.';
                let next_is_dot_or_eq = i < chars.len() && (chars[i] == '.' || chars[i] == '=');
                if !prev_is_dot && !next_is_dot_or_eq {
                    if let Some(info) = self.vars.get(&word) {
                        match info.kind {
                            VarKind::Int | VarKind::Float => res.push_str(&format!("R{}", info.reg)),
                            VarKind::Tensor => res.push_str(&format!("TR{}", info.reg)),
                            VarKind::Cr => res.push_str(&format!("CR{}", info.reg)),
                        }
                        continue;
                    }
                }
                res.push_str(&word);
            } else {
                res.push(c);
                i += 1;
            }
        }
        res
    }

    /// Parse a single atom (integer literal, float literal, or variable) into a register.
    /// Returns (reg, is_float).
    fn eval_atom(
        &mut self,
        expr: &str,
        target_tmp: u8,
        line: usize,
        raw: &str,
    ) -> Result<(u8, bool), CompileError> {
        let e = expr.trim();
        if let Some(info) = self.vars.get(e).cloned() {
            return match info.kind {
                VarKind::Int => Ok((info.reg, false)),
                VarKind::Float => Ok((info.reg, true)),
                _ => Err(err(line, raw, format!("variable '{}' is not a scalar", e))),
            };
        }
        if let Some(r_str) = e.strip_prefix('R') {
            if !r_str.is_empty() && r_str.chars().all(|c| c.is_ascii_digit()) {
                let r: u8 = r_str.parse().map_err(|_| err(line, raw, "invalid register"))?;
                return Ok((r, false));
            }
        }
        if let Ok(iv) = parse_int_lit(e) {
            self.emit_load_int(target_tmp, iv);
            return Ok((target_tmp, false));
        }
        if let Ok(fv) = e.parse::<f64>() {
            self.emit_load_float(target_tmp, fv);
            return Ok((target_tmp, true));
        }
        Err(err(line, raw, format!("unknown expression atom '{}'", e)))
    }

    /// Evaluate a scalar expression (atom, function call, binary arithmetic, or comparison) into `dst`.
    /// Returns true if the resulting value is Float, false if Int.
    fn eval_scalar_expr(
        &mut self,
        expr: &str,
        dst: u8,
        line: usize,
        raw: &str,
    ) -> Result<bool, CompileError> {
        let e = expr.trim();

        // Function call: name(args...) or mod.name(args...)
        if let Some((fname, args_str)) = split_call(e) {
            if let Some(fdef) = self.functions.get(fname).cloned() {
                let args = split_args(args_str);
                if args.len() != fdef.params.len() {
                    return Err(err(
                        line,
                        raw,
                        format!(
                            "function '{}' expects {} args, got {}",
                            fname,
                            fdef.params.len(),
                            args.len()
                        ),
                    ));
                }
                for (arg_expr, &preg) in args.iter().zip(fdef.param_regs.iter()) {
                    self.eval_scalar_expr(arg_expr, preg, line, raw)?;
                }
                self.emit(format!("call {}", fdef.label));
                if dst != fdef.ret_reg {
                    self.emit(format!("R{} = state.load(addr={})", dst, fdef.ret_reg));
                }
                return Ok(false);
            }
        }

        // Comparisons: ==, !=, <=, >=, <, >
        for (op_str, cmp_name) in [
            ("==", "EQ"),
            ("!=", "NE"),
            ("<=", "LE"),
            (">=", "GE"),
            ("<", "LT"),
            (">", "GT"),
        ] {
            if let Some((lhs, rhs)) = split_top_level(e, op_str) {
                let (ra, fa) = self.eval_atom(lhs, TMP_A, line, raw)?;
                let (rb, fb) = self.eval_atom(rhs, TMP_B, line, raw)?;
                let fa_reg = if fa {
                    ra
                } else {
                    self.emit(format!("R{} = scalar.i2f(R{})", TMP_A, ra));
                    TMP_A
                };
                let fb_reg = if fb {
                    rb
                } else {
                    self.emit(format!("R{} = scalar.i2f(R{})", TMP_B, rb));
                    TMP_B
                };
                self.emit(format!(
                    "R{} = scalar.fcmp(R{}, R{}, op={})",
                    dst, fa_reg, fb_reg, cmp_name
                ));
                return Ok(false);
            }
        }

        // Binary arithmetic: +, -, *, /, %
        for op_str in [" + ", " - ", " * ", " / ", " % "] {
            if let Some((lhs, rhs)) = split_top_level(e, op_str) {
                let (ra, fa) = self.eval_atom(lhs, TMP_A, line, raw)?;
                let (rb, fb) = self.eval_atom(rhs, TMP_B, line, raw)?;
                let is_float = fa || fb;
                if is_float {
                    let fa_reg = if fa {
                        ra
                    } else {
                        self.emit(format!("R{} = scalar.i2f(R{})", TMP_A, ra));
                        TMP_A
                    };
                    let fb_reg = if fb {
                        rb
                    } else {
                        self.emit(format!("R{} = scalar.i2f(R{})", TMP_B, rb));
                        TMP_B
                    };
                    let sop = match op_str.trim() {
                        "+" => "fadd",
                        "-" => "fsub",
                        "*" => "fmul",
                        "/" => "fdiv",
                        _ => return Err(err(line, raw, "modulo '%' is only supported for integers")),
                    };
                    self.emit(format!("R{} = scalar.{}(R{}, R{})", dst, sop, fa_reg, fb_reg));
                    return Ok(true);
                } else {
                    let sop = match op_str.trim() {
                        "+" => "add",
                        "-" => "sub",
                        "*" => "mul",
                        "/" => "div",
                        "%" => "mod",
                        _ => unreachable!(),
                    };
                    self.emit(format!("R{} = scalar.{}(R{}, R{})", dst, sop, ra, rb));
                    return Ok(false);
                }
            }
        }

        // Single atom
        let (r, is_float) = self.eval_atom(e, dst, line, raw)?;
        if r != dst {
            self.emit(format!("R{} = state.load(addr={})", dst, r));
        }
        Ok(is_float)
    }

    fn collect_block(
        lines: &[(usize, String)],
        idx: &mut usize,
        open_line: usize,
        open_text: &str,
    ) -> Result<Vec<(usize, String)>, CompileError> {
        let mut depth = 1usize;
        let mut body = Vec::new();
        while *idx < lines.len() {
            let (ln, txt) = &lines[*idx];
            *idx += 1;
            let trimmed = txt.trim();
            if trimmed == "}" || trimmed.starts_with("} else") {
                depth -= 1;
                if depth == 0 {
                    if trimmed.starts_with("} else") {
                        // Put back for caller to inspect else
                        *idx -= 1;
                    }
                    return Ok(body);
                }
            }
            if trimmed.ends_with('{') {
                depth += 1;
            }
            body.push((*ln, txt.clone()));
        }
        Err(err(open_line, open_text, "unclosed '{' block"))
    }

    /// Pre-pass: extract `module` blocks, `import` directives, and `fn` definitions.
    fn extract_decls(
        &mut self,
        lines: &[(usize, String)],
        prefix: Option<&str>,
    ) -> Result<Vec<(usize, String)>, CompileError> {
        let mut top_level = Vec::new();
        let mut i = 0;
        while i < lines.len() {
            let (ln, txt) = &lines[i];
            let trimmed = txt.trim();
            if let Some(raw_rest) = trimmed.strip_prefix("import ") {
                let rest = raw_rest.trim();
                let (mod_name, src) = if let Some(after_open) = rest.strip_prefix('"') {
                    let end_q = after_open
                        .find('"')
                        .ok_or_else(|| err(*ln, trimmed, "unclosed string in import"))?;
                    let path_str = &after_open[..end_q];
                    let after = after_open[end_q + 1..].trim();
                    let alias = after
                        .strip_prefix("as ")
                        .map(|s| s.trim().to_string())
                        .unwrap_or_else(|| {
                            Path::new(path_str)
                                .file_stem()
                                .and_then(|s| s.to_str())
                                .unwrap_or("mod")
                                .to_string()
                        });
                    let src = if let Some(s) = self.modules.get(path_str).or_else(|| self.modules.get(&alias)) {
                        s.clone()
                    } else if let Some(dir) = &self.base_dir {
                        let full = Path::new(dir).join(path_str);
                        std::fs::read_to_string(&full)
                            .map_err(|e| err(*ln, trimmed, format!("cannot import '{}': {}", full.display(), e)))?
                    } else {
                        return Err(err(*ln, trimmed, format!("module '{}' not found", path_str)));
                    };
                    (alias, src)
                } else {
                    let name = rest.to_string();
                    if let Some(s) = self.modules.get(&name).cloned() {
                        (name, s)
                    } else {
                        // Inline module already declared or will be declared in same file
                        i += 1;
                        continue;
                    }
                };
                let mod_lines = tokenize_lines(&src);
                self.extract_decls(&mod_lines, Some(&mod_name))?;
                i += 1;
                continue;
            }
            if let Some(mod_hdr) = trimmed.strip_prefix("module ").and_then(|s| s.strip_suffix('{')) {
                let name = mod_hdr.trim().to_string();
                let open_ln = *ln;
                let open_txt = trimmed.to_string();
                i += 1;
                let body = Self::collect_block(lines, &mut i, open_ln, &open_txt)?;
                self.extract_decls(&body, Some(&name))?;
                continue;
            }
            if let Some(fn_hdr) = trimmed.strip_prefix("fn ").and_then(|s| s.strip_suffix('{')) {
                let header = fn_hdr.trim();
                let (raw_name, params_str) = split_call(header)
                    .ok_or_else(|| err(*ln, trimmed, "expected fn name(params) {"))?;
                let full_name = match prefix {
                    Some(p) => format!("{}.{}", p, raw_name),
                    None => raw_name.to_string(),
                };
                let params: Vec<String> = split_args(params_str)
                    .into_iter()
                    .map(|s| s.to_string())
                    .collect();
                let mut param_regs = Vec::with_capacity(params.len());
                for _ in &params {
                    param_regs.push(self.alloc_r(*ln, trimmed)?);
                }
                let ret_reg = self.alloc_r(*ln, trimmed)?;
                let label = format!("__fn_{}", full_name.replace('.', "_"));
                let open_ln = *ln;
                let open_txt = trimmed.to_string();
                i += 1;
                let body = Self::collect_block(lines, &mut i, open_ln, &open_txt)?;
                self.functions.insert(
                    full_name,
                    FnDef {
                        label,
                        params,
                        param_regs,
                        ret_reg,
                        body,
                    },
                );
                continue;
            }
            top_level.push((*ln, txt.clone()));
            i += 1;
        }
        Ok(top_level)
    }

    fn lower_block(&mut self, lines: &[(usize, String)]) -> Result<(), CompileError> {
        let mut i = 0;
        while i < lines.len() {
            let (ln, txt) = &lines[i];
            let trimmed = txt.trim();
            if trimmed.is_empty() {
                i += 1;
                continue;
            }

            // ── let declaration ──
            if let Some(rest) = trimmed.strip_prefix("let ") {
                let (lhs, rhs) = rest
                    .split_once('=')
                    .ok_or_else(|| err(*ln, trimmed, "let declaration requires '='"))?;
                let lhs = lhs.trim();
                let rhs = rhs.trim();
                let (name, explicit_kind) = if let Some((n, ty)) = lhs.split_once(':') {
                    let k = match ty.trim() {
                        "int" | "i64" => VarKind::Int,
                        "float" | "f64" => VarKind::Float,
                        "tensor" | "TR" => VarKind::Tensor,
                        "cr" | "CR" | "identity" => VarKind::Cr,
                        other => return Err(err(*ln, trimmed, format!("unknown type '{}'", other))),
                    };
                    (n.trim().to_string(), Some(k))
                } else {
                    (lhs.to_string(), None)
                };

                let inferred = explicit_kind.unwrap_or_else(|| infer_kind_from_rhs(rhs));
                match inferred {
                    VarKind::Tensor => {
                        let tr = self.alloc_tr(*ln, trimmed)?;
                        let rhs_sub = self.subst_vars(rhs);
                        self.vars.insert(name, VarInfo { kind: VarKind::Tensor, reg: tr });
                        self.emit(format!("TR{} = {}", tr, rhs_sub));
                    }
                    VarKind::Cr => {
                        let cr = self.alloc_cr(*ln, trimmed)?;
                        let rhs_sub = self.subst_vars(rhs);
                        self.vars.insert(name, VarInfo { kind: VarKind::Cr, reg: cr });
                        self.emit(format!("CR{} = {}", cr, rhs_sub));
                    }
                    VarKind::Int | VarKind::Float => {
                        let r = self.alloc_r(*ln, trimmed)?;
                        if is_canonical_rhs(rhs) {
                            let rhs_sub = self.subst_vars(rhs);
                            self.vars.insert(name, VarInfo { kind: inferred, reg: r });
                            self.emit(format!("R{} = {}", r, rhs_sub));
                        } else {
                            let is_f = self.eval_scalar_expr(rhs, r, *ln, trimmed)?;
                            let final_kind = explicit_kind.unwrap_or(if is_f {
                                VarKind::Float
                            } else {
                                VarKind::Int
                            });
                            self.vars.insert(name, VarInfo { kind: final_kind, reg: r });
                        }
                    }
                }
                i += 1;
                continue;
            }

            // ── if / else block ──
            if let Some(if_hdr) = trimmed.strip_prefix("if ").and_then(|s| s.strip_suffix('{')) {
                let cond_str = if_hdr.trim();
                let open_ln = *ln;
                let open_txt = trimmed.to_string();
                i += 1;
                let then_body = Self::collect_block(lines, &mut i, open_ln, &open_txt)?;
                let mut else_body = Vec::new();
                if i < lines.len() && lines[i].1.trim().starts_with("} else") {
                    let else_ln = lines[i].0;
                    let else_txt = lines[i].1.trim().to_string();
                    i += 1;
                    else_body = Self::collect_block(lines, &mut i, else_ln, &else_txt)?;
                }

                let then_lbl = self.fresh_label("then");
                let else_lbl = self.fresh_label("else");
                let end_lbl = self.fresh_label("endif");

                self.eval_scalar_expr(cond_str, TMP_COND, open_ln, &open_txt)?;
                if else_body.is_empty() {
                    self.emit(format!(
                        "if R{}: goto {} else: goto {}",
                        TMP_COND, then_lbl, end_lbl
                    ));
                    self.emit(format!("{}:", then_lbl));
                    self.lower_block(&then_body)?;
                    self.emit(format!("{}:", end_lbl));
                } else {
                    self.emit(format!(
                        "if R{}: goto {} else: goto {}",
                        TMP_COND, then_lbl, else_lbl
                    ));
                    self.emit(format!("{}:", then_lbl));
                    self.lower_block(&then_body)?;
                    self.emit_load_int(TMP_C, 1);
                    self.emit(format!("if R{}: goto {}", TMP_C, end_lbl));
                    self.emit(format!("{}:", else_lbl));
                    self.lower_block(&else_body)?;
                    self.emit(format!("{}:", end_lbl));
                }
                continue;
            }

            // ── while loop ──
            if let Some(w_hdr) = trimmed.strip_prefix("while ").and_then(|s| s.strip_suffix('{')) {
                let cond_str = w_hdr.trim();
                let open_ln = *ln;
                let open_txt = trimmed.to_string();
                i += 1;
                let body = Self::collect_block(lines, &mut i, open_ln, &open_txt)?;

                let start_lbl = self.fresh_label("while");
                let body_lbl = self.fresh_label("wbody");
                let end_lbl = self.fresh_label("wend");

                self.emit(format!("{}:", start_lbl));
                self.eval_scalar_expr(cond_str, TMP_COND, open_ln, &open_txt)?;
                self.emit(format!(
                    "if R{}: goto {} else: goto {}",
                    TMP_COND, body_lbl, end_lbl
                ));
                self.emit(format!("{}:", body_lbl));
                self.lower_block(&body)?;
                self.emit_load_int(TMP_C, 1);
                self.emit(format!("if R{}: goto {}", TMP_C, start_lbl));
                self.emit(format!("{}:", end_lbl));
                continue;
            }

            // ── for i in start..end { ... } ──
            if let Some(f_hdr) = trimmed.strip_prefix("for ").and_then(|s| s.strip_suffix('{')) {
                let header = f_hdr.trim();
                let (var_name, range_str) = header
                    .split_once(" in ")
                    .ok_or_else(|| err(*ln, trimmed, "expected 'for <var> in <start>..<end> {'"))?;
                let (start_expr, end_expr) = range_str
                    .split_once("..")
                    .ok_or_else(|| err(*ln, trimmed, "expected '<start>..<end>' range in for loop"))?;
                let var_name = var_name.trim().to_string();
                let open_ln = *ln;
                let open_txt = trimmed.to_string();
                i += 1;
                let body = Self::collect_block(lines, &mut i, open_ln, &open_txt)?;

                let ivar_reg = if let Some(info) = self.vars.get(&var_name) {
                    info.reg
                } else {
                    let r = self.alloc_r(open_ln, &open_txt)?;
                    self.vars.insert(var_name.clone(), VarInfo { kind: VarKind::Int, reg: r });
                    r
                };
                let end_reg = self.alloc_r(open_ln, &open_txt)?;
                self.eval_scalar_expr(start_expr.trim(), ivar_reg, open_ln, &open_txt)?;
                self.eval_scalar_expr(end_expr.trim(), end_reg, open_ln, &open_txt)?;

                let start_lbl = self.fresh_label("for");
                let body_lbl = self.fresh_label("fbody");
                let end_lbl = self.fresh_label("fend");

                self.emit(format!("{}:", start_lbl));
                self.emit(format!("R{} = scalar.i2f(R{})", TMP_A, ivar_reg));
                self.emit(format!("R{} = scalar.i2f(R{})", TMP_B, end_reg));
                self.emit(format!(
                    "R{} = scalar.fcmp(R{}, R{}, op=LT)",
                    TMP_COND, TMP_A, TMP_B
                ));
                self.emit(format!(
                    "if R{}: goto {} else: goto {}",
                    TMP_COND, body_lbl, end_lbl
                ));
                self.emit(format!("{}:", body_lbl));
                self.lower_block(&body)?;
                self.emit_load_int(TMP_A, 1);
                self.emit(format!("R{} = scalar.add(R{}, R{})", ivar_reg, ivar_reg, TMP_A));
                self.emit_load_int(TMP_C, 1);
                self.emit(format!("if R{}: goto {}", TMP_C, start_lbl));
                self.emit(format!("{}:", end_lbl));
                continue;
            }

            // ── return expr (inside fn) ──
            if trimmed == "return" || trimmed.starts_with("return ") {
                if let Some(ret_reg) = self.current_fn_ret {
                    if let Some(expr) = trimmed.strip_prefix("return ") {
                        self.eval_scalar_expr(expr.trim(), ret_reg, *ln, trimmed)?;
                    }
                    self.emit("return");
                } else {
                    self.emit(self.subst_vars(trimmed));
                }
                i += 1;
                continue;
            }

            // ── Variable reassignment: name = expr ──
            if let Some((lhs, rhs)) = trimmed.split_once('=') {
                let lhs_t = lhs.trim();
                let rhs_t = rhs.trim();
                if !lhs_t.contains(' ') && !rhs_t.starts_with('=') {
                    if let Some(info) = self.vars.get(lhs_t).cloned() {
                        match info.kind {
                            VarKind::Tensor => {
                                let rhs_sub = self.subst_vars(rhs_t);
                                self.emit(format!("TR{} = {}", info.reg, rhs_sub));
                            }
                            VarKind::Cr => {
                                let rhs_sub = self.subst_vars(rhs_t);
                                self.emit(format!("CR{} = {}", info.reg, rhs_sub));
                            }
                            VarKind::Int | VarKind::Float => {
                                if is_canonical_rhs(rhs_t) {
                                    let rhs_sub = self.subst_vars(rhs_t);
                                    self.emit(format!("R{} = {}", info.reg, rhs_sub));
                                } else {
                                    self.eval_scalar_expr(rhs_t, info.reg, *ln, trimmed)?;
                                }
                            }
                        }
                        i += 1;
                        continue;
                    }
                }
            }

            // ── Standalone function call: foo(a, b) ──
            if let Some((fname, args_str)) = split_call(trimmed) {
                if let Some(fdef) = self.functions.get(fname).cloned() {
                    let args = split_args(args_str);
                    if args.len() != fdef.params.len() {
                        return Err(err(*ln, trimmed, format!("function '{}' arg count mismatch", fname)));
                    }
                    for (arg_expr, &preg) in args.iter().zip(fdef.param_regs.iter()) {
                        self.eval_scalar_expr(arg_expr, preg, *ln, trimmed)?;
                    }
                    self.emit(format!("call {}", fdef.label));
                    i += 1;
                    continue;
                }
            }

            // ── Passthrough canonical ROSETTA line with variable substitution ──
            self.emit(self.subst_vars(trimmed));
            i += 1;
        }
        Ok(())
    }
}

fn tokenize_lines(source: &str) -> Vec<(usize, String)> {
    source
        .lines()
        .enumerate()
        .filter_map(|(i, raw)| {
            let s = strip_comment(raw).trim();
            if s.is_empty() {
                None
            } else {
                Some((i + 1, s.to_string()))
            }
        })
        .collect()
}

fn parse_int_lit(s: &str) -> Result<i64, ()> {
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).map(|v| v as i64).map_err(|_| ())
    } else {
        s.parse::<i64>().map_err(|_| ())
    }
}

fn infer_kind_from_rhs(rhs: &str) -> VarKind {
    let r = rhs.trim();
    if r.starts_with("tensor.")
        || r.starts_with("attention.")
        || r.starts_with("linalg.solve")
        || r.starts_with("linalg.lstsq")
        || r.starts_with("linalg.inv")
        || r.starts_with("linalg.pinv")
        || r.starts_with("linalg.nullspace")
        || r.starts_with("linalg.colspace")
        || r.starts_with("linalg.rowspace")
        || r.starts_with("linalg.gram_schmidt")
        || r.starts_with("linalg.matpow")
        || r.starts_with("linalg.matexp")
        || r.starts_with("linalg.matlog")
        || r.starts_with("linalg.complex")
    {
        VarKind::Tensor
    } else if r.starts_with("identity.derive")
        || r.starts_with("identity.establish_baseline")
        || r.starts_with("identity.reconstruct")
        || r.starts_with("identity.rotate")
        || r.starts_with("identity.split")
    {
        VarKind::Cr
    } else if r.starts_with("linalg.det") || r.starts_with("linalg.trace") {
        VarKind::Float
    } else {
        VarKind::Int
    }
}

fn is_canonical_rhs(rhs: &str) -> bool {
    let r = rhs.trim();
    r.starts_with("tensor.")
        || r.starts_with("attention.")
        || r.starts_with("state.")
        || r.starts_with("consensus.")
        || r.starts_with("identity.")
        || r.starts_with("scalar.")
        || r.starts_with("linalg.")
}

fn split_call(s: &str) -> Option<(&str, &str)> {
    let open = s.find('(')?;
    if !s.ends_with(')') {
        return None;
    }
    let name = s[..open].trim();
    if name.is_empty()
        || !name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.')
    {
        return None;
    }
    Some((name, &s[open + 1..s.len() - 1]))
}

fn split_args(s: &str) -> Vec<&str> {
    let t = s.trim();
    if t.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut start = 0;
    for (i, c) in t.char_indices() {
        match c {
            '(' | '[' => depth += 1,
            ')' | ']' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                out.push(t[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    out.push(t[start..].trim());
    out
}

fn split_top_level<'a>(s: &'a str, op: &str) -> Option<(&'a str, &'a str)> {
    let bytes = s.as_bytes();
    let op_bytes = op.as_bytes();
    if bytes.len() < op_bytes.len() {
        return None;
    }
    let mut depth = 0usize;
    let mut in_str = false;
    for i in 0..=(bytes.len() - op_bytes.len()) {
        match bytes[i] {
            b'"' => in_str = !in_str,
            b'(' | b'[' if !in_str => depth += 1,
            b')' | b']' if !in_str => depth = depth.saturating_sub(1),
            _ => {}
        }
        if !in_str && depth == 0 && &bytes[i..i + op_bytes.len()] == op_bytes {
            let lhs = s[..i].trim();
            let rhs = s[i + op_bytes.len()..].trim();
            if !lhs.is_empty() && !rhs.is_empty() {
                return Some((lhs, rhs));
            }
        }
    }
    None
}

/// Lower higher-level ROSETTA source into canonical labeled ROSETTA text.
pub fn lower_hl(
    source: &str,
    modules: &HashMap<String, String>,
    base_dir: Option<&str>,
) -> Result<String, CompileError> {
    let lines = tokenize_lines(source);
    let mut lowerer = Lowerer::new(modules.clone(), base_dir.map(|s| s.to_string()));
    let top_level = lowerer.extract_decls(&lines, None)?;

    lowerer.lower_block(&top_level)?;

    // Ensure main code halts before function subroutine definitions
    let has_funcs = !lowerer.functions.is_empty();
    if has_funcs {
        let last_is_halt = lowerer.out.last().map(|s| s.trim() == "halt").unwrap_or(false);
        if !last_is_halt {
            lowerer.emit("halt");
        }
    }

    // Emit function bodies in deterministic sorted order
    let mut fn_names: Vec<String> = lowerer.functions.keys().cloned().collect();
    fn_names.sort();
    for fname in fn_names {
        let fdef = lowerer.functions.get(&fname).unwrap().clone();
        let saved_vars = lowerer.vars.clone();
        for (pname, &preg) in fdef.params.iter().zip(fdef.param_regs.iter()) {
            lowerer.vars.insert(
                pname.clone(),
                VarInfo {
                    kind: VarKind::Int,
                    reg: preg,
                },
            );
        }
        lowerer.current_fn_ret = Some(fdef.ret_reg);
        lowerer.emit(format!("{}:", fdef.label));
        lowerer.lower_block(&fdef.body)?;
        if lowerer.out.last().map(|s| !s.trim().starts_with("return")).unwrap_or(true) {
            lowerer.emit("return");
        }
        lowerer.current_fn_ret = None;
        lowerer.vars = saved_vars;
    }

    Ok(lowerer.out.join("
"))
}
