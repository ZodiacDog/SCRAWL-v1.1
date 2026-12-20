//! SCRAWL Register File, Tensor Type, and Low-Precision ML DTypes
//!
//! 256 general registers (64-bit), 64 tensor registers, 16 context registers.
//! Zero external dependencies — includes bit-exact IEEE-754 binary16 (f16),
//! bfloat16 (bf16), and symmetric int8 quantization in pure Rust.
//!
//! ML Innovations Research Lab · Michael L. McKnight (ML) · Pheba, Mississippi · 2026
//! Contributor: Korg (AI assistant, Grok Bot)

/// Tensor data types (0..=7 preserved from v1.1; 8..=9 added in v1.5)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum DType {
    Float32  = 0,
    Float16  = 1,
    Int32    = 2,
    Int16    = 3,
    Int8     = 4,
    Uint8    = 5,
    Bool     = 6,
    Float64  = 7,
    BFloat16 = 8,
    Int64    = 9,
}

impl DType {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Float32),
            1 => Some(Self::Float16),
            2 => Some(Self::Int32),
            3 => Some(Self::Int16),
            4 => Some(Self::Int8),
            5 => Some(Self::Uint8),
            6 => Some(Self::Bool),
            7 => Some(Self::Float64),
            8 => Some(Self::BFloat16),
            9 => Some(Self::Int64),
            _ => None,
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "f32" | "float32" => Some(Self::Float32),
            "f16" | "float16" => Some(Self::Float16),
            "i32" | "int32" => Some(Self::Int32),
            "i16" | "int16" => Some(Self::Int16),
            "i8" | "int8" => Some(Self::Int8),
            "u8" | "uint8" => Some(Self::Uint8),
            "bool" => Some(Self::Bool),
            "f64" | "float64" => Some(Self::Float64),
            "bf16" | "bfloat16" => Some(Self::BFloat16),
            "i64" | "int64" => Some(Self::Int64),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Float32 => "f32",
            Self::Float16 => "f16",
            Self::Int32 => "i32",
            Self::Int16 => "i16",
            Self::Int8 => "i8",
            Self::Uint8 => "u8",
            Self::Bool => "bool",
            Self::Float64 => "f64",
            Self::BFloat16 => "bf16",
            Self::Int64 => "i64",
        }
    }

    /// Storage size in bytes per element.
    pub fn element_bytes(self) -> usize {
        match self {
            Self::Int8 | Self::Uint8 | Self::Bool => 1,
            Self::Float16 | Self::BFloat16 | Self::Int16 => 2,
            Self::Float32 | Self::Int32 => 4,
            Self::Float64 | Self::Int64 => 8,
        }
    }
}

// ═══════════════════════════════════════════════════════════════
// BIT-EXACT IEEE-754 BINARY16 (f16) & BFLOAT16 (bf16) CONVERSIONS
// ═══════════════════════════════════════════════════════════════

/// Convert IEEE-754 binary32 (`f32`) to IEEE-754 binary16 (`f16`) bit pattern
/// using round-to-nearest-even. Handles zero, subnormals, normals, overflow to
/// ±infinity, and NaN payload preservation.
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 0xFF {
        // Inf or NaN
        if frac == 0 {
            return sign | 0x7C00;
        }
        // Preserve quiet NaN with non-zero payload
        let nan_frac = ((frac >> 13) as u16).max(1);
        return sign | 0x7C00 | 0x0200 | nan_frac;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        // Overflow to ±Inf
        return sign | 0x7C00;
    }
    if unbiased < -24 {
        // Underflow to ±0
        return sign;
    }
    if unbiased < -14 {
        // Subnormal f16
        let mant = frac | 0x0080_0000;
        let shift = (-14 - unbiased) as u32 + 13; // 14..=23
        let half = 1u32 << (shift - 1);
        let mask = (1u32 << shift) - 1;
        let mut sub = mant >> shift;
        let rem = mant & mask;
        if rem > half || (rem == half && (sub & 1) != 0) {
            sub += 1;
        }
        return sign | (sub as u16);
    }

    // Normal f16
    let h_exp = (unbiased + 15) as u32;
    let mut h_frac = frac >> 13;
    let rem = frac & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && (h_frac & 1) != 0) {
        h_frac += 1;
        if h_frac == 0x0400 {
            let next_exp = h_exp + 1;
            if next_exp >= 31 {
                return sign | 0x7C00;
            }
            return sign | ((next_exp as u16) << 10);
        }
    }
    sign | ((h_exp as u16) << 10) | (h_frac as u16)
}

/// Convert IEEE-754 binary16 (`f16`) bit pattern to `f32`.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x03FF) as u32;

    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal f16 -> normalize to f32
        let mut m = frac;
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f32_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f32_exp | (m << 13));
    }
    if exp == 31 {
        if frac == 0 {
            return f32::from_bits(sign | 0x7F80_0000);
        }
        return f32::from_bits(sign | 0x7FC0_0000 | (frac << 13));
    }
    let f32_exp = (exp + 112) << 23;
    f32::from_bits(sign | f32_exp | (frac << 13))
}

/// Convert IEEE-754 binary32 (`f32`) to bfloat16 (`bf16`) bit pattern
/// using round-to-nearest-even.
pub fn f32_to_bf16(val: f32) -> u16 {
    let bits = val.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        // NaN -> quiet NaN
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7FFF + lsb;
    ((bits.wrapping_add(rounding_bias)) >> 16) as u16
}

/// Convert bfloat16 (`bf16`) bit pattern to `f32`.
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Low-precision packed storage backing a converted or quantized tensor.
#[derive(Debug, Clone, PartialEq)]
pub enum PackedData {
    None,
    F16(Vec<u16>),
    BF16(Vec<u16>),
    I8(Vec<i8>),
}

/// N-dimensional tensor — pure Rust, no external dependencies.
/// `data` holds the canonical `f64` view (dequantized for low-precision dtypes)
/// while `packed` holds real bit-exact `f16` / `bf16` / quantized `int8` storage.
#[derive(Debug, Clone)]
pub struct Tensor {
    pub data: Vec<f64>,
    pub shape: Vec<usize>,
    pub dtype: DType,
    pub quant_scale: f64,
    pub quant_zero_point: i32,
    pub packed: PackedData,
}

impl Tensor {
    pub fn new(data: Vec<f64>, shape: Vec<usize>) -> Result<Self, String> {
        let expected: usize = shape.iter().product();
        if data.len() != expected {
            return Err(format!(
                "Data length {} doesn't match shape {:?} (expected {})",
                data.len(), shape, expected
            ));
        }
        Ok(Self {
            data,
            shape,
            dtype: DType::Float32,
            quant_scale: 1.0,
            quant_zero_point: 0,
            packed: PackedData::None,
        })
    }

    pub fn with_dtype(data: Vec<f64>, shape: Vec<usize>, dtype: DType) -> Result<Self, String> {
        let base = Self::new(data, shape)?;
        Ok(base.convert_dtype(dtype))
    }

    pub fn zeros(shape: Vec<usize>) -> Self {
        let size: usize = shape.iter().product();
        Self {
            data: vec![0.0; size],
            shape,
            dtype: DType::Float32,
            quant_scale: 1.0,
            quant_zero_point: 0,
            packed: PackedData::None,
        }
    }

    pub fn fill(shape: Vec<usize>, value: f64) -> Self {
        let size: usize = shape.iter().product();
        Self {
            data: vec![value; size],
            shape,
            dtype: DType::Float32,
            quant_scale: 1.0,
            quant_zero_point: 0,
            packed: PackedData::None,
        }
    }

    pub fn ndim(&self) -> usize { self.shape.len() }
    pub fn size(&self) -> usize { self.data.len() }

    /// Actual packed byte footprint for this tensor's dtype.
    pub fn byte_size(&self) -> usize {
        self.size() * self.dtype.element_bytes()
    }

    /// Convert tensor to target `DType` with real precision/quantization semantics.
    pub fn convert_dtype(&self, target: DType) -> Tensor {
        match target {
            DType::Float16 => {
                let raw: Vec<u16> = self.data.iter().map(|&x| f32_to_f16(x as f32)).collect();
                let data: Vec<f64> = raw.iter().map(|&h| f16_to_f32(h) as f64).collect();
                Tensor {
                    data,
                    shape: self.shape.clone(),
                    dtype: DType::Float16,
                    quant_scale: 1.0,
                    quant_zero_point: 0,
                    packed: PackedData::F16(raw),
                }
            }
            DType::BFloat16 => {
                let raw: Vec<u16> = self.data.iter().map(|&x| f32_to_bf16(x as f32)).collect();
                let data: Vec<f64> = raw.iter().map(|&b| bf16_to_f32(b) as f64).collect();
                Tensor {
                    data,
                    shape: self.shape.clone(),
                    dtype: DType::BFloat16,
                    quant_scale: 1.0,
                    quant_zero_point: 0,
                    packed: PackedData::BF16(raw),
                }
            }
            DType::Int8 => {
                let max_abs = self.data.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
                let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
                let raw: Vec<i8> = self
                    .data
                    .iter()
                    .map(|&x| (x / scale).round().clamp(-127.0, 127.0) as i8)
                    .collect();
                let data: Vec<f64> = raw.iter().map(|&q| q as f64 * scale).collect();
                Tensor {
                    data,
                    shape: self.shape.clone(),
                    dtype: DType::Int8,
                    quant_scale: scale,
                    quant_zero_point: 0,
                    packed: PackedData::I8(raw),
                }
            }
            DType::Float32 => {
                let data: Vec<f64> = self.data.iter().map(|&x| (x as f32) as f64).collect();
                Tensor {
                    data,
                    shape: self.shape.clone(),
                    dtype: DType::Float32,
                    quant_scale: 1.0,
                    quant_zero_point: 0,
                    packed: PackedData::None,
                }
            }
            DType::Float64 => Tensor {
                data: self.data.clone(),
                shape: self.shape.clone(),
                dtype: DType::Float64,
                quant_scale: 1.0,
                quant_zero_point: 0,
                packed: PackedData::None,
            },
            DType::Int64 => {
                let data: Vec<f64> = self.data.iter().map(|&x| (x.round() as i64) as f64).collect();
                Tensor {
                    data,
                    shape: self.shape.clone(),
                    dtype: DType::Int64,
                    quant_scale: 1.0,
                    quant_zero_point: 0,
                    packed: PackedData::None,
                }
            }
            DType::Int32 => {
                let data: Vec<f64> = self
                    .data
                    .iter()
                    .map(|&x| x.round().clamp(i32::MIN as f64, i32::MAX as f64) as i32 as f64)
                    .collect();
                Tensor {
                    data,
                    shape: self.shape.clone(),
                    dtype: DType::Int32,
                    quant_scale: 1.0,
                    quant_zero_point: 0,
                    packed: PackedData::None,
                }
            }
            DType::Int16 => {
                let data: Vec<f64> = self
                    .data
                    .iter()
                    .map(|&x| x.round().clamp(i16::MIN as f64, i16::MAX as f64) as i16 as f64)
                    .collect();
                Tensor {
                    data,
                    shape: self.shape.clone(),
                    dtype: DType::Int16,
                    quant_scale: 1.0,
                    quant_zero_point: 0,
                    packed: PackedData::None,
                }
            }
            DType::Uint8 => {
                let data: Vec<f64> = self
                    .data
                    .iter()
                    .map(|&x| x.round().clamp(0.0, 255.0) as u8 as f64)
                    .collect();
                Tensor {
                    data,
                    shape: self.shape.clone(),
                    dtype: DType::Uint8,
                    quant_scale: 1.0,
                    quant_zero_point: 0,
                    packed: PackedData::None,
                }
            }
            DType::Bool => {
                let data: Vec<f64> = self
                    .data
                    .iter()
                    .map(|&x| if x != 0.0 { 1.0 } else { 0.0 })
                    .collect();
                Tensor {
                    data,
                    shape: self.shape.clone(),
                    dtype: DType::Bool,
                    quant_scale: 1.0,
                    quant_zero_point: 0,
                    packed: PackedData::None,
                }
            }
        }
    }

    /// Matrix multiplication / dot product (uses naive default; VM routes through MathBackend)
    pub fn dot(&self, other: &Tensor) -> Result<Tensor, String> {
        if self.ndim() == 1 && other.ndim() == 1 {
            if self.shape[0] != other.shape[0] {
                return Err("Dot: incompatible shapes".to_string());
            }
            let result: f64 = self.data.iter()
                .zip(other.data.iter())
                .map(|(a, b)| a * b)
                .sum();
            return Tensor::new(vec![result], vec![1]);
        }
        if self.ndim() == 2 && other.ndim() == 2 {
            let (m, k1) = (self.shape[0], self.shape[1]);
            let (k2, n) = (other.shape[0], other.shape[1]);
            if k1 != k2 {
                return Err(format!("Matmul: {:?} x {:?} incompatible", self.shape, other.shape));
            }
            let mut result = vec![0.0; m * n];
            crate::backend::gemm_f64(
                crate::backend::MathBackend::default_best(),
                m,
                n,
                k1,
                &self.data,
                &other.data,
                &mut result,
            );
            return Tensor::new(result, vec![m, n]);
        }
        Err(format!("Dot not implemented for ndim {} x {}", self.ndim(), other.ndim()))
    }

    /// Element-wise multiplication
    pub fn hadamard(&self, other: &Tensor) -> Result<Tensor, String> {
        if self.shape != other.shape {
            return Err("Hadamard: shape mismatch".to_string());
        }
        let data: Vec<f64> = self.data.iter()
            .zip(other.data.iter())
            .map(|(a, b)| a * b)
            .collect();
        Tensor::new(data, self.shape.clone())
    }

    /// Element-wise addition (returns new tensor)
    pub fn add(&self, other: &Tensor) -> Result<Tensor, String> {
        if self.shape != other.shape {
            return Err("Add: shape mismatch".to_string());
        }
        let data: Vec<f64> = self.data.iter()
            .zip(other.data.iter())
            .map(|(a, b)| a + b)
            .collect();
        Tensor::new(data, self.shape.clone())
    }

    /// Scale by scalar (returns new tensor)
    pub fn scale(&self, factor: f64) -> Tensor {
        let data: Vec<f64> = self.data.iter().map(|x| x * factor).collect();
        Tensor {
            data,
            shape: self.shape.clone(),
            dtype: self.dtype,
            quant_scale: self.quant_scale,
            quant_zero_point: self.quant_zero_point,
            packed: PackedData::None,
        }
    }

    // ── v1.1: In-place operations (zero allocation) ──

    pub fn add_inplace(&mut self, other: &Tensor) -> &mut Self {
        assert_eq!(self.shape, other.shape, "Add inplace: shape mismatch");
        for (a, b) in self.data.iter_mut().zip(other.data.iter()) {
            *a += b;
        }
        self.packed = PackedData::None;
        self
    }

    pub fn scale_inplace(&mut self, factor: f64) -> &mut Self {
        for x in self.data.iter_mut() {
            *x *= factor;
        }
        self.packed = PackedData::None;
        self
    }

    pub fn sub_inplace(&mut self, other: &Tensor) -> &mut Self {
        assert_eq!(self.shape, other.shape, "Sub inplace: shape mismatch");
        for (a, b) in self.data.iter_mut().zip(other.data.iter()) {
            *a -= b;
        }
        self.packed = PackedData::None;
        self
    }

    pub fn hadamard_inplace(&mut self, other: &Tensor) -> &mut Self {
        assert_eq!(self.shape, other.shape, "Hadamard inplace: shape mismatch");
        for (a, b) in self.data.iter_mut().zip(other.data.iter()) {
            *a *= b;
        }
        self.packed = PackedData::None;
        self
    }

    /// Reshape (preserves dtype & packed data)
    pub fn reshape(&self, new_shape: Vec<usize>) -> Result<Tensor, String> {
        let new_size: usize = new_shape.iter().product();
        if new_size != self.size() {
            return Err(format!("Cannot reshape {:?} to {:?}", self.shape, new_shape));
        }
        Ok(Tensor {
            data: self.data.clone(),
            shape: new_shape,
            dtype: self.dtype,
            quant_scale: self.quant_scale,
            quant_zero_point: self.quant_zero_point,
            packed: self.packed.clone(),
        })
    }

    /// L2 normalize
    pub fn l2_normalize(&self) -> Tensor {
        let norm: f64 = self.data.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm > 0.0 {
            self.scale(1.0 / norm)
        } else {
            self.clone()
        }
    }

    /// Sum reduction
    pub fn reduce_sum(&self) -> f64 {
        self.data.iter().sum()
    }
}

impl PartialEq for Tensor {
    fn eq(&self, other: &Self) -> bool {
        if self.shape != other.shape { return false; }
        self.data.iter().zip(other.data.iter())
            .all(|(a, b)| (a - b).abs() < 1e-6)
    }
}

// ═══════════════════════════════════════════════════════════════
// REGISTER FILE
// ═══════════════════════════════════════════════════════════════

/// SCRAWL virtual machine register file.
/// R0-R255: General purpose (64-bit), TR0-TR63: Tensor, CR0-CR15: Context.
pub struct RegisterFile {
    pub general: [u64; 256],
    pub tensor: [Option<Tensor>; 64],
    pub context: [Option<Vec<u8>>; 16],
    pub pc: usize,
    pub zero_flag: bool,
    pub overflow_flag: bool,
    pub halted: bool,
}

impl RegisterFile {
    pub fn new() -> Self {
        Self {
            general: [0u64; 256],
            tensor: std::array::from_fn(|_| None),
            context: std::array::from_fn(|_| None),
            pc: 0,
            zero_flag: false,
            overflow_flag: false,
            halted: false,
        }
    }

    pub fn get_reg(&self, index: u8) -> u64 {
        self.general[index as usize]
    }

    pub fn set_reg(&mut self, index: u8, value: u64) {
        self.general[index as usize] = value;
        self.zero_flag = value == 0;
    }

    pub fn get_freg(&self, index: u8) -> f64 {
        f64::from_bits(self.general[index as usize])
    }

    pub fn set_freg(&mut self, index: u8, value: f64) {
        self.general[index as usize] = value.to_bits();
        self.zero_flag = value == 0.0;
    }

    pub fn get_treg(&self, index: u8) -> Option<&Tensor> {
        if (index as usize) < 64 {
            self.tensor[index as usize].as_ref()
        } else {
            None
        }
    }

    pub fn set_treg(&mut self, index: u8, tensor: Tensor) {
        if (index as usize) < 64 {
            self.tensor[index as usize] = Some(tensor);
        }
    }

    pub fn get_creg(&self, index: u8) -> Option<&Vec<u8>> {
        if (index as usize) < 16 {
            self.context[index as usize].as_ref()
        } else {
            None
        }
    }

    pub fn set_creg(&mut self, index: u8, value: Vec<u8>) {
        if (index as usize) < 16 {
            self.context[index as usize] = Some(value);
        }
    }

    pub fn reset(&mut self) {
        self.general = [0u64; 256];
        self.tensor = std::array::from_fn(|_| None);
        self.context = std::array::from_fn(|_| None);
        self.pc = 0;
        self.zero_flag = false;
        self.overflow_flag = false;
        self.halted = false;
    }
}

impl Default for RegisterFile {
    fn default() -> Self { Self::new() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tensor_dot_1d() {
        let a = Tensor::new(vec![1.0, 2.0, 3.0], vec![3]).unwrap();
        let b = Tensor::new(vec![4.0, 5.0, 6.0], vec![3]).unwrap();
        let c = a.dot(&b).unwrap();
        assert!((c.data[0] - 32.0).abs() < 1e-6);
    }

    #[test]
    fn test_tensor_matmul() {
        let a = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap();
        let b = Tensor::new(vec![5.0, 6.0, 7.0, 8.0], vec![2, 2]).unwrap();
        let c = a.dot(&b).unwrap();
        assert_eq!(c.shape, vec![2, 2]);
        assert!((c.data[0] - 19.0).abs() < 1e-6);
    }

    #[test]
    fn test_inplace_chain() {
        let mut t = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], vec![4]).unwrap();
        let bias = Tensor::new(vec![0.1, 0.2, 0.3, 0.4], vec![4]).unwrap();
        let obj_ptr = &t as *const Tensor;
        t.add_inplace(&bias).scale_inplace(2.0);
        assert_eq!(&t as *const Tensor, obj_ptr);
        assert!((t.data[0] - 2.2).abs() < 1e-6);
        assert!((t.data[3] - 8.8).abs() < 1e-6);
    }

    #[test]
    fn test_register_file() {
        let mut rf = RegisterFile::new();
        rf.set_reg(42, 0xDEADBEEF);
        assert_eq!(rf.get_reg(42), 0xDEADBEEF);
        rf.set_reg(0, 0);
        assert!(rf.zero_flag);
    }

    #[test]
    fn test_f16_bit_exact() {
        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(f32_to_f16(-0.0), 0x8000);
        assert_eq!(f32_to_f16(1.0), 0x3C00);
        assert_eq!(f32_to_f16(-2.0), 0xC000);
        assert_eq!(f32_to_f16(65504.0), 0x7BFF); // max normal f16
        assert_eq!(f32_to_f16(100000.0), 0x7C00); // +inf overflow
        assert_eq!(f32_to_f16(f32::INFINITY), 0x7C00);
        assert_eq!(f32_to_f16(f32::NEG_INFINITY), 0xFC00);
        assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
        // Subnormal round-trip: smallest positive subnormal = 2^-24
        let min_sub = f16_to_f32(0x0001);
        assert!((min_sub - 5.9604645e-8).abs() < 1e-12);
        assert_eq!(f32_to_f16(min_sub), 0x0001);
    }

    #[test]
    fn test_bf16_bit_exact() {
        assert_eq!(f32_to_bf16(0.0), 0x0000);
        assert_eq!(f32_to_bf16(1.0), 0x3F80);
        assert_eq!(f32_to_bf16(-2.0), 0xC000);
        assert_eq!(f32_to_bf16(f32::INFINITY), 0x7F80);
        assert!(bf16_to_f32(f32_to_bf16(f32::NAN)).is_nan());
        let pi_bf16 = bf16_to_f32(f32_to_bf16(std::f32::consts::PI));
        assert!((pi_bf16 - 3.140625).abs() < 1e-6);
    }

    #[test]
    fn test_int8_symmetric_quantization() {
        let t = Tensor::new(vec![-1.0, -0.5, 0.0, 0.5, 1.0], vec![5]).unwrap();
        let q = t.convert_dtype(DType::Int8);
        assert_eq!(q.dtype, DType::Int8);
        assert_eq!(q.byte_size(), 5);
        assert!(matches!(q.packed, PackedData::I8(ref v) if v == &vec![-127, -64, 0, 64, 127]));
        for (a, b) in t.data.iter().zip(q.data.iter()) {
            assert!((a - b).abs() < 0.01);
        }
    }
}
