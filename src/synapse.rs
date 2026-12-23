//! SYNAPSE v1.0 / v1.6 — Binary Wire Format
//!
//! Frame format:
//! `Magic | Version | Flags | SeqID | PayloadLen | Payload | [KeyID(8) | HMAC-SHA256(32)] | CRC-32C`
//!
//! Each instruction encodes as: opcode (1 byte) + operand_count (1 byte) + operands (variable)
//!
//! Operand type tags:
//! - 0x01: Int (varint u64)
//! - 0x02: Float (IEEE-754 f64, 8 bytes little-endian)
//! - 0x03: List (varint len + varint elements)
//! - 0x04: Str (varint byte len + UTF-8 bytes; v1.5 extension, backward compatible)
//!
//! Signed frames (v1.6):
//! When `SYNAPSE_FLAG_SIGNED` (0x02) is set in the Flags byte, a 40-byte authentication
//! trailer (`key_id: u64 LE` + `HMAC-SHA256(key, frame[..payload_end + 8])`) immediately
//! follows the payload and precedes the trailing CRC-32C checksum.
//!
//! ML Innovations Research Lab · Michael L. McKnight (ML) · Pheba, Mississippi · 2026
//! Contributor: Korg (AI assistant, Grok Bot)

use crate::identity::sha256;
use crate::opcodes::Opcode;

/// Magic bytes identifying a SYNAPSE frame
pub const SYNAPSE_MAGIC: [u8; 4] = [0x53, 0x43, 0x52, 0x57]; // "SCRW"
pub const SYNAPSE_VERSION: u8 = 0x10; // v1.0 wire header (preserved for 100% compatibility)
/// Frame flag: payload may contain LEX_CALL (0x60) idiom references.
pub const SYNAPSE_FLAG_LEXICON: u8 = 0x01;
/// Frame flag (v1.6): frame carries a 40-byte KeyID + HMAC-SHA256 authentication trailer.
pub const SYNAPSE_FLAG_SIGNED: u8 = 0x02;

/// Length in bytes of the signed-frame trailer: 8-byte key_id + 32-byte HMAC-SHA256.
pub const SYNAPSE_SIGNATURE_TRAILER_LEN: usize = 40;

/// Operand value — can be integer, float, list of integers, or UTF-8 string
#[derive(Debug, Clone, PartialEq)]
pub enum Operand {
    Int(i64),
    Float(f64),
    List(Vec<i64>),
    Str(String),
}

/// A single SCRAWL instruction with opcode and operands
#[derive(Debug, Clone)]
pub struct Instruction {
    pub opcode: Opcode,
    pub operands: Vec<Operand>,
}

impl Instruction {
    pub fn new(opcode: Opcode, operands: Vec<Operand>) -> Self {
        Self { opcode, operands }
    }

    pub fn mnemonic(&self) -> &'static str {
        self.opcode.mnemonic()
    }
}

/// Pure-Rust HMAC-SHA256 (RFC 2104) using SCRAWL's built-in SHA-256.
pub fn hmac_sha256(key: &[u8], message: &[u8]) -> [u8; 32] {
    const BLOCK_SIZE: usize = 64;
    let mut k_block = [0u8; BLOCK_SIZE];
    if key.len() > BLOCK_SIZE {
        let hashed = sha256(key);
        k_block[..32].copy_from_slice(&hashed);
    } else {
        k_block[..key.len()].copy_from_slice(key);
    }

    let mut ipad = [0u8; BLOCK_SIZE];
    let mut opad = [0u8; BLOCK_SIZE];
    for i in 0..BLOCK_SIZE {
        ipad[i] = k_block[i] ^ 0x36;
        opad[i] = k_block[i] ^ 0x5c;
    }

    let mut inner = Vec::with_capacity(BLOCK_SIZE + message.len());
    inner.extend_from_slice(&ipad);
    inner.extend_from_slice(message);
    let inner_hash = sha256(&inner);

    let mut outer = Vec::with_capacity(BLOCK_SIZE + 32);
    outer.extend_from_slice(&opad);
    outer.extend_from_slice(&inner_hash);
    sha256(&outer)
}

/// Constant-time equality check for 32-byte authentication tags.
pub fn constant_time_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff: u8 = 0;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

/// CRC-32C (Castagnoli) for frame integrity
pub fn crc32c(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFFFFFF;
    for &byte in data {
        crc ^= byte as u32;
        for _ in 0..8 {
            if crc & 1 != 0 {
                crc = (crc >> 1) ^ 0x82F63B78;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

/// Encode a varint (variable-length integer)
pub fn encode_varint(value: u64) -> Vec<u8> {
    let mut result = Vec::new();
    let mut v = value;
    loop {
        let mut byte = (v & 0x7F) as u8;
        v >>= 7;
        if v != 0 {
            byte |= 0x80;
        }
        result.push(byte);
        if v == 0 { break; }
    }
    result
}

/// Decode a varint, returning (value, bytes_consumed)
pub fn decode_varint(data: &[u8]) -> (u64, usize) {
    let mut value: u64 = 0;
    let mut shift = 0;
    let mut i = 0;
    loop {
        if i >= data.len() { break; }
        let byte = data[i];
        value |= ((byte & 0x7F) as u64) << shift;
        i += 1;
        if byte & 0x80 == 0 { break; }
        shift += 7;
    }
    (value, i)
}

/// SYNAPSE frame encoder
pub struct SynapseEncoder {
    sequence_id: u32,
    flags: u8,
}

impl SynapseEncoder {
    pub fn new() -> Self {
        Self { sequence_id: 0, flags: 0 }
    }

    pub fn with_flags(flags: u8) -> Self {
        Self { sequence_id: 0, flags }
    }

    pub fn set_flags(&mut self, flags: u8) {
        self.flags = flags;
    }

    fn encode_payload(instructions: &[Instruction]) -> Vec<u8> {
        let mut payload = Vec::new();

        // Encode instruction count as varint
        payload.extend(encode_varint(instructions.len() as u64));

        for inst in instructions {
            payload.push(inst.opcode.to_byte());
            payload.push(inst.operands.len() as u8);

            for op in &inst.operands {
                match op {
                    Operand::Int(v) => {
                        payload.push(0x01); // type tag: int
                        payload.extend(encode_varint(*v as u64));
                    }
                    Operand::Float(v) => {
                        payload.push(0x02); // type tag: float
                        payload.extend(&v.to_le_bytes());
                    }
                    Operand::List(items) => {
                        payload.push(0x03); // type tag: list
                        payload.extend(encode_varint(items.len() as u64));
                        for &item in items {
                            payload.extend(encode_varint(item as u64));
                        }
                    }
                    Operand::Str(s) => {
                        payload.push(0x04); // type tag: utf-8 string (v1.5)
                        let bytes = s.as_bytes();
                        payload.extend(encode_varint(bytes.len() as u64));
                        payload.extend(bytes);
                    }
                }
            }
        }
        payload
    }

    /// Encode a program into a SYNAPSE frame
    pub fn encode_frame(&mut self, instructions: &[Instruction]) -> Vec<u8> {
        let payload = Self::encode_payload(instructions);

        let mut frame = Vec::new();
        frame.extend(&SYNAPSE_MAGIC);
        frame.push(SYNAPSE_VERSION);
        frame.push(self.flags);
        frame.extend(&self.sequence_id.to_le_bytes());
        frame.extend(encode_varint(payload.len() as u64));
        frame.extend(&payload);

        let checksum = crc32c(&frame);
        frame.extend(&checksum.to_le_bytes());

        self.sequence_id += 1;
        frame
    }

    /// Encode a program into an authenticated SYNAPSE frame signed with HMAC-SHA256.
    ///
    /// Sets `SYNAPSE_FLAG_SIGNED` (0x02), appends `key_id` (8 bytes LE) and the
    /// 32-byte HMAC-SHA256 tag over the header, payload, and `key_id`, and seals
    /// the entire frame with CRC-32C.
    pub fn encode_signed_frame(
        &mut self,
        instructions: &[Instruction],
        key_id: u64,
        key: &[u8],
    ) -> Vec<u8> {
        let payload = Self::encode_payload(instructions);
        let flags = self.flags | SYNAPSE_FLAG_SIGNED;

        let mut frame = Vec::new();
        frame.extend(&SYNAPSE_MAGIC);
        frame.push(SYNAPSE_VERSION);
        frame.push(flags);
        frame.extend(&self.sequence_id.to_le_bytes());
        frame.extend(encode_varint(payload.len() as u64));
        frame.extend(&payload);
        frame.extend(&key_id.to_le_bytes());

        let tag = hmac_sha256(key, &frame);
        frame.extend(&tag);

        let checksum = crc32c(&frame);
        frame.extend(&checksum.to_le_bytes());

        self.sequence_id += 1;
        frame
    }
}

impl Default for SynapseEncoder {
    fn default() -> Self { Self::new() }
}

/// Returns true if the SYNAPSE frame header has `SYNAPSE_FLAG_SIGNED` set.
pub fn is_signed_frame(frame: &[u8]) -> bool {
    frame.len() >= 14 && frame[0..4] == SYNAPSE_MAGIC && (frame[5] & SYNAPSE_FLAG_SIGNED) != 0
}

/// SYNAPSE frame decoder
pub struct SynapseDecoder;

impl SynapseDecoder {
    pub fn new() -> Self { Self }

    fn parse_header_and_payload<'a>(
        &self,
        frame: &'a [u8],
    ) -> Result<(u8, u32, usize, &'a [u8], usize), String> {
        if frame.len() < 14 {
            return Err("Frame too short".to_string());
        }
        if frame[0..4] != SYNAPSE_MAGIC {
            return Err("Invalid SYNAPSE magic".to_string());
        }
        let crc_offset = frame.len() - 4;
        let stored_crc = u32::from_le_bytes([
            frame[crc_offset],
            frame[crc_offset + 1],
            frame[crc_offset + 2],
            frame[crc_offset + 3],
        ]);
        let computed_crc = crc32c(&frame[..crc_offset]);
        if stored_crc != computed_crc {
            return Err("CRC mismatch".to_string());
        }

        let mut offset = 4;
        let _version = frame[offset];
        offset += 1;
        let flags = frame[offset];
        offset += 1;
        let seq_id = u32::from_le_bytes([
            frame[offset],
            frame[offset + 1],
            frame[offset + 2],
            frame[offset + 3],
        ]);
        offset += 4;

        let (payload_len, consumed) = decode_varint(&frame[offset..]);
        offset += consumed;
        let payload_end = offset + payload_len as usize;
        if payload_end > crc_offset {
            return Err("Truncated payload".to_string());
        }
        Ok((flags, seq_id, payload_end, &frame[offset..payload_end], crc_offset))
    }

    fn decode_payload(&self, payload: &[u8]) -> Result<Vec<Instruction>, String> {
        let mut pos = 0;
        let (inst_count, consumed) = decode_varint(payload);
        pos += consumed;

        let mut instructions = Vec::with_capacity(inst_count as usize);

        for _ in 0..inst_count {
            if pos >= payload.len() { break; }

            let opcode_byte = payload[pos]; pos += 1;
            let opcode = Opcode::from_byte(opcode_byte)
                .ok_or(format!("Unknown opcode: 0x{:02X}", opcode_byte))?;

            let op_count = payload[pos] as usize; pos += 1;

            let mut operands = Vec::with_capacity(op_count);
            for _ in 0..op_count {
                if pos >= payload.len() { break; }
                let type_tag = payload[pos]; pos += 1;
                match type_tag {
                    0x01 => {
                        let (v, c) = decode_varint(&payload[pos..]);
                        pos += c;
                        operands.push(Operand::Int(v as i64));
                    }
                    0x02 => {
                        let bytes: [u8; 8] = payload[pos..pos + 8].try_into()
                            .map_err(|_| "Truncated float")?;
                        pos += 8;
                        operands.push(Operand::Float(f64::from_le_bytes(bytes)));
                    }
                    0x03 => {
                        let (len, c) = decode_varint(&payload[pos..]);
                        pos += c;
                        let mut items = Vec::with_capacity(len as usize);
                        for _ in 0..len {
                            let (v, c) = decode_varint(&payload[pos..]);
                            pos += c;
                            items.push(v as i64);
                        }
                        operands.push(Operand::List(items));
                    }
                    0x04 => {
                        let (len, c) = decode_varint(&payload[pos..]);
                        pos += c;
                        let len = len as usize;
                        if pos + len > payload.len() {
                            return Err("Truncated string operand".to_string());
                        }
                        let s = std::str::from_utf8(&payload[pos..pos + len])
                            .map_err(|e| format!("Invalid UTF-8 string operand: {}", e))?
                            .to_string();
                        pos += len;
                        operands.push(Operand::Str(s));
                    }
                    _ => return Err(format!("Unknown operand type: 0x{:02X}", type_tag)),
                }
            }

            instructions.push(Instruction::new(opcode, operands));
        }

        Ok(instructions)
    }

    /// Decode a SYNAPSE frame into instructions (checks magic and CRC-32C).
    pub fn decode_frame(&self, frame: &[u8]) -> Result<Vec<Instruction>, String> {
        let (_flags, _seq_id, _payload_end, payload, _crc_offset) =
            self.parse_header_and_payload(frame)?;
        self.decode_payload(payload)
    }

    /// Verify a signed SYNAPSE frame's HMAC-SHA256 signature without decoding instructions.
    /// Returns the authenticated `key_id` on success.
    pub fn verify_frame_signature(&self, frame: &[u8], key: &[u8]) -> Result<u64, String> {
        let (flags, _seq_id, payload_end, _payload, crc_offset) =
            self.parse_header_and_payload(frame)?;
        if (flags & SYNAPSE_FLAG_SIGNED) == 0 {
            return Err("Frame is not signed (SYNAPSE_FLAG_SIGNED not set)".to_string());
        }
        if crc_offset != payload_end + SYNAPSE_SIGNATURE_TRAILER_LEN {
            return Err("Invalid signed frame trailer length".to_string());
        }
        let key_id_bytes: [u8; 8] = frame[payload_end..payload_end + 8]
            .try_into()
            .map_err(|_| "Truncated key_id")?;
        let key_id = u64::from_le_bytes(key_id_bytes);
        let stored_tag: [u8; 32] = frame[payload_end + 8..crc_offset]
            .try_into()
            .map_err(|_| "Truncated signature tag")?;
        let computed_tag = hmac_sha256(key, &frame[..payload_end + 8]);
        if !constant_time_eq_32(&stored_tag, &computed_tag) {
            return Err("Signature verification failed: invalid key or tampered frame".to_string());
        }
        Ok(key_id)
    }

    /// Verify a signed SYNAPSE frame and decode its instructions, returning `(instructions, key_id)`.
    pub fn decode_verified_frame(
        &self,
        frame: &[u8],
        key: &[u8],
    ) -> Result<(Vec<Instruction>, u64), String> {
        let key_id = self.verify_frame_signature(frame, key)?;
        let instructions = self.decode_frame(frame)?;
        Ok((instructions, key_id))
    }
}

impl Default for SynapseDecoder {
    fn default() -> Self { Self::new() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::opcodes::*;

    #[test]
    fn test_varint_roundtrip() {
        for v in [0u64, 1, 127, 128, 16383, 16384, 0xCAFE, u64::MAX] {
            let encoded = encode_varint(v);
            let (decoded, _) = decode_varint(&encoded);
            assert_eq!(decoded, v);
        }
    }

    #[test]
    fn test_crc32c() {
        let crc = crc32c(b"hello");
        assert_ne!(crc, 0);
        assert_eq!(crc, crc32c(b"hello"));
        assert_ne!(crc, crc32c(b"world"));
    }

    #[test]
    fn test_hmac_sha256_rfc4231_case2() {
        // RFC 4231 Test Case 2: key = "Jefe", data = "what do ya want for nothing?"
        let tag = hmac_sha256(b"Jefe", b"what do ya want for nothing?");
        let hex: String = tag.iter().map(|b| format!("{:02x}", b)).collect();
        assert_eq!(
            hex,
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );
    }

    #[test]
    fn test_frame_encode_decode() {
        let instructions = vec![
            Instruction::new(
                Opcode::Identity(IdentityOp::Derive),
                vec![Operand::Int(0), Operand::Int(0xCAFE), Operand::Int(16)],
            ),
            Instruction::new(
                Opcode::Identity(IdentityOp::Verify),
                vec![Operand::Int(0), Operand::Int(0), Operand::Int(1)],
            ),
            Instruction::new(
                Opcode::Tensor(TensorOp::Einsum),
                vec![Operand::Int(2), Operand::Str("ij,jk->ik".into()), Operand::Int(0), Operand::Int(1)],
            ),
            Instruction::new(
                Opcode::Execution(ExecutionOp::Halt),
                vec![],
            ),
        ];

        let mut encoder = SynapseEncoder::new();
        let frame = encoder.encode_frame(&instructions);

        let decoder = SynapseDecoder::new();
        let decoded = decoder.decode_frame(&frame).unwrap();

        assert_eq!(decoded.len(), instructions.len());
        assert_eq!(decoded[0].opcode, instructions[0].opcode);
        assert_eq!(decoded[2].opcode, Opcode::Tensor(TensorOp::Einsum));
        assert_eq!(decoded[2].operands[1], Operand::Str("ij,jk->ik".into()));
        assert_eq!(decoded[3].opcode, Opcode::Execution(ExecutionOp::Halt));
    }

    #[test]
    fn test_signed_frame_roundtrip_and_tamper_detection() {
        let instructions = vec![
            Instruction::new(
                Opcode::Identity(IdentityOp::Derive),
                vec![Operand::Int(0), Operand::Int(0xCAFE), Operand::Int(16)],
            ),
            Instruction::new(Opcode::Execution(ExecutionOp::Halt), vec![]),
        ];
        let key = b"ml-innovations-signing-secret-key";
        let key_id: u64 = 0x1234_5678_9ABC_DEF0;

        let mut enc = SynapseEncoder::new();
        let signed = enc.encode_signed_frame(&instructions, key_id, key);
        assert!(is_signed_frame(&signed));

        let dec = SynapseDecoder::new();
        let (decoded, verified_key_id) = dec.decode_verified_frame(&signed, key).unwrap();
        assert_eq!(verified_key_id, key_id);
        assert_eq!(decoded.len(), 2);

        // Wrong key must fail
        assert!(dec.decode_verified_frame(&signed, b"wrong-key").is_err());

        // Tampering with payload + recomputing CRC must still fail HMAC verification
        let mut tampered = signed.clone();
        tampered[12] ^= 0x01;
        let crc_off = tampered.len() - 4;
        let new_crc = crc32c(&tampered[..crc_off]);
        tampered[crc_off..].copy_from_slice(&new_crc.to_le_bytes());
        let err = dec.decode_verified_frame(&tampered, key).unwrap_err();
        assert!(err.contains("Signature verification failed"), "unexpected error: {}", err);

        // Unsigned frame must be rejected by decode_verified_frame
        let unsigned = enc.encode_frame(&instructions);
        assert!(!is_signed_frame(&unsigned));
        assert!(dec.decode_verified_frame(&unsigned, key).is_err());
    }
}
