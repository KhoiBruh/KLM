"""Byte-level chat template using 1-byte ASCII control delimiters.

Delimiters (never appear in normal UTF-8 prose/code):
  0x00 (NUL): DOC_SEP — conversation boundary (matches pretraining DOC_SEP)
  0x01 (SOH): SYS_BYTE — start of system message
  0x02 (STX): USR_BYTE — start of user message
  0x03 (ETX): AST_BYTE — start of assistant message
  0x04 (EOT): EOT_BYTE — end of turn (used directly as 1-byte stop_byte in generation)
"""
from __future__ import annotations

DOC_SEP_BYTE = 0x00
SYS_BYTE = 0x01
USR_BYTE = 0x02
AST_BYTE = 0x03
EOT_BYTE = 0x04

CONTROL_BYTES = frozenset((DOC_SEP_BYTE, SYS_BYTE, USR_BYTE, AST_BYTE, EOT_BYTE))

ROLE_TO_BYTE = {
	"system": SYS_BYTE,
	"user": USR_BYTE,
	"human": USR_BYTE,
	"assistant": AST_BYTE,
	"gpt": AST_BYTE,
	"model": AST_BYTE,
}

# Precomputed translation table to strip control bytes 0x00..0x04 from raw text.
_STRIP_CTRL = bytes([DOC_SEP_BYTE, SYS_BYTE, USR_BYTE, AST_BYTE, EOT_BYTE])


def sanitize_text(text: str) -> bytes:
	"""Encode UTF-8 and strip reserved chat control bytes (0x00..0x04)."""
	raw = text.encode("utf-8", errors="replace")
	return raw.translate(None, _STRIP_CTRL)


def encode_turn(role: str, content: str) -> bytes:
	"""Encode a single chat turn: <ROLE_BYTE><sanitized_utf8><EOT_BYTE>."""
	r = role.strip().lower()
	if r not in ROLE_TO_BYTE:
		raise ValueError(f"Unsupported chat role: {role!r}")
	return bytes([ROLE_TO_BYTE[r]]) + sanitize_text(content) + bytes([EOT_BYTE])


def encode_conversation(
	messages: list[dict[str, str]],
	add_doc_sep: bool = True,
) -> tuple[bytes, bytes]:
	"""Encode a multi-turn conversation into (data_bytes, loss_mask_bytes).

	Both returned byte strings have identical length L.
	loss_mask_bytes[i] == 1 iff data_bytes[i] belongs to an assistant response
	content OR its closing EOT_BYTE (0x04). All role markers, system/user turns,
	and DOC_SEP bytes have mask == 0.
	When slicing a window seq[i : i + seq_len + 1], use:
	  x = seq[:-1], y = seq[1:], loss_mask = mask[1:]
	"""
	data_parts: list[bytes] = []
	mask_parts: list[bytes] = []

	if add_doc_sep:
		data_parts.append(bytes([DOC_SEP_BYTE]))
		mask_parts.append(b"\x00")

	for msg in messages:
		role_raw = msg.get("role") or msg.get("from") or ""
		content = msg.get("content") if "content" in msg else msg.get("value", "")
		if not isinstance(content, str):
			content = str(content) if content is not None else ""
		r = role_raw.strip().lower()
		if r not in ROLE_TO_BYTE:
			continue
		role_b = ROLE_TO_BYTE[r]
		body = sanitize_text(content)
		is_ast = (role_b == AST_BYTE)

		data_parts.append(bytes([role_b]) + body + bytes([EOT_BYTE]))
		if is_ast:
			# Mask 0 on AST_BYTE marker, 1 on assistant content + closing EOT_BYTE.
			mask_parts.append(b"\x00" + (b"\x01" * (len(body) + 1)))
		else:
			mask_parts.append(b"\x00" * (len(body) + 2))

	return b"".join(data_parts), b"".join(mask_parts)


def format_prompt(
	messages: list[dict[str, str]],
	add_generation_prompt: bool = True,
	add_doc_sep: bool = True,
) -> bytes:
	"""Format full conversation history into prompt bytes ready for generation."""
	parts: list[bytes] = []
	if add_doc_sep:
		parts.append(bytes([DOC_SEP_BYTE]))
	for msg in messages:
		parts.append(encode_turn(msg["role"], msg["content"]))
	if add_generation_prompt:
		parts.append(bytes([AST_BYTE]))
	return b"".join(parts)


def format_incremental_user_turn(
	user_text: str,
	system_prompt: str | None = None,
	is_first_turn: bool = False,
	prev_ended_with_eot: bool = True,
) -> bytes:
	"""Format ONLY the new bytes to feed into an active incremental KV-cache.

	- On the first turn: [DOC_SEP] + [optional SYS turn] + USR turn + AST_BYTE.
	- On subsequent turns: [optional EOT if previous generation hit max_new without EOT] + USR turn + AST_BYTE.
	"""
	parts: list[bytes] = []
	if is_first_turn:
		parts.append(bytes([DOC_SEP_BYTE]))
		if system_prompt:
			parts.append(encode_turn("system", system_prompt))
	elif not prev_ended_with_eot:
		parts.append(bytes([EOT_BYTE]))
	parts.append(encode_turn("user", user_text))
	parts.append(bytes([AST_BYTE]))
	return b"".join(parts)
