# -*- coding: utf-8 -*-

from __future__ import annotations

import logging
import time

from typing import TYPE_CHECKING, Final

from .buffer import HeapJitterBuffer as JitterBuffer
from .rtp import FakePacket
from .utils import add_wrapped

from discord.opus import Decoder
try:
    from davey import MediaType
    has_dave = True
except ImportError:
    has_dave = False

if TYPE_CHECKING:
    from typing import Optional, Tuple, Dict, Callable, Any
    from .rtp import AudioPacket
    from .sinks import AudioSink
    from .router import PacketRouter
    from .voice_client import VoiceRecvClient
    from .types import MemberOrUser as User

    EventCB = Callable[..., Any]
    EventData = Tuple[str, Tuple[Any, ...], Dict[str, Any]]

log = logging.getLogger(__name__)

__all__ = [
    'VoiceData',
]


class VoiceData:
    """Container object for audio data and source user."""

    __slots__ = ('packet', 'source', 'pcm')

    def __init__(self, packet: AudioPacket, source: Optional[User], *, pcm: Optional[bytes] = None):
        self.packet: AudioPacket = packet
        self.source: Optional[User] = source
        self.pcm: bytes = pcm if pcm else b''

    @property
    def opus(self) -> Optional[bytes]:
        return self.packet.decrypted_data


class PacketDecoder:
    def __init__(self, router: PacketRouter, ssrc: int):
        self.router: PacketRouter = router
        self.ssrc: int = ssrc

        self._decoder: Optional[Decoder] = None if self.sink.wants_opus() else Decoder()
        self._buffer: JitterBuffer = JitterBuffer()
        self._cached_id: Optional[int] = None

        self.vc: VoiceRecvClient = self.sink.voice_client # type: ignore
        # 0.5.4a: dave_session is None when the call isn't E2EE (protocol 0 /
        # downgraded). Calling it unguarded raised AttributeError inside
        # feed_rtp, which stopped the whole reader.
        dave_session = getattr(self.vc._connection, 'dave_session', None)
        if dave_session is not None:
            dave_session.set_passthrough_mode(True, 10)

        self._last_seq: int = -1
        self._last_ts: int = -1

        # Throttle for the DAVE drop/skip summary line (see
        # _maybe_log_dave): undecryptable packets arrive at ~50/s while
        # a session establishes and must not flood the log.
        self._dave_log_at: float = 0.0

    @property
    def sink(self) -> AudioSink:
        return self.router.sink

    def _get_user(self, user_id: int) -> Optional[User]:
        vc: VoiceRecvClient = self.sink.voice_client  # type: ignore
        return vc.guild.get_member(user_id) or vc.client.get_user(user_id)

    def _get_cached_member(self) -> Optional[User]:
        return self._get_user(self._cached_id) if self._cached_id else None

    def _flag_ready_state(self):
        if self._buffer.peek():
            self.router.waiter.register(self)
        else:
            self.router.waiter.unregister(self)

    def push_packet(self, packet: AudioPacket) -> None:
        self._buffer.push(packet)
        self._flag_ready_state()

    def pop_data(self, *, timeout: float = 0) -> Optional[VoiceData]:
        packet = self._get_next_packet(timeout)
        self._flag_ready_state()

        if packet is None:
            return

        return self._process_packet(packet)

    def set_user_id(self, user_id: int) -> None:
        self._cached_id = user_id

    def reset(self) -> None:
        self._buffer.reset()
        self._decoder = None if self.sink.wants_opus() else Decoder()
        self._last_seq = self._last_ts = -1
        self._flag_ready_state()

    def destroy(self) -> None:
        self._buffer.reset()
        self._decoder = None
        self._flag_ready_state()

    def _get_next_packet(self, timeout: float) -> Optional[AudioPacket]:
        packet = self._buffer.pop(timeout=timeout)

        if packet is None:
            # Gets the last (buffered) packet out (i think)
            # TODO: revist this, might be an issue
            if self._buffer:
                packets = self._buffer.flush()
                if any(packets[1:]):
                    log.warning(
                        "%s packets were lost being flushed in decoder-%s\n --> (last=%s) %s",
                        len(packets) - 1,
                        self.ssrc,
                        self._last_seq,
                        [p.sequence for p in packets],
                    )
                return packets[0]
            return
        elif not packet:
            packet = self._make_fakepacket()

        return packet

    def _make_fakepacket(self) -> FakePacket:
        seq = add_wrapped(self._last_seq, 1)
        ts = add_wrapped(self._last_ts, Decoder.SAMPLES_PER_FRAME, wrap=2**32)
        return FakePacket(self.ssrc, seq, ts)

    def _process_packet(self, packet: AudioPacket) -> VoiceData:
        pcm = None

        member = self._get_cached_member()

        if member is None:
            self._cached_id = self.sink.voice_client._get_id_from_ssrc(self.ssrc)  # type: ignore
            member = self._get_cached_member()

        # DAVE (E2EE) handling — davey USAGE.md decrypt gating. The
        # session only becomes ready after prepare_transition (driven
        # by the caller's transition hook; discord.py 2.7.1 never calls
        # it), so `ready` is False for the whole handshake window.
        # Packets in that window are still DAVE-encrypted on the wire:
        # Opus "decoding" them yields loud noise, not silence, so they
        # must be dropped here and never passed on as PCM. Likewise a
        # packet whose sender we cannot identify cannot be decrypted
        # (decrypt needs the sender's user id) and is dropped, not
        # failed — and decrypt is never called with a None member
        # (previously `member.id` raised AttributeError, dropping the
        # packet while inflating dave_failures).
        session = getattr(self.vc._connection, 'dave_session', None)
        if (
            has_dave
            and packet
            and not packet.is_silence()
            and packet.decrypted_data
            and session is not None
            and getattr(self.vc._connection, 'dave_protocol_version', 0)
        ):
            user_id = self._cached_id
            if user_id is None:
                self._count_dave('dave_skipped')
                self._maybe_log_dave()
                self._last_seq = packet.sequence
                self._last_ts = packet.timestamp
                return VoiceData(packet, None, pcm=b'')
            if self._dave_can_decrypt(session, user_id):
                try:
                    packet.decrypted_data = session.decrypt(user_id, MediaType.audio,
                                                            bytes(packet.decrypted_data))
                except Exception:
                    # counted so callers can tell a dead DAVE session from silence
                    reader = getattr(self.router, 'reader', None)
                    if reader is not None and hasattr(reader, 'dave_failures'):
                        reader.dave_failures += 1
                    self._count_dave('dave_dropped')
                    self._maybe_log_dave()
                    self._last_seq = packet.sequence
                    self._last_ts = packet.timestamp
                    return VoiceData(packet, None, pcm=b'')
                self._count_dave('dave_ok')
            else:
                # Session not ready, or this sender may not pass
                # through: the payload is still DAVE-encrypted, so
                # decoding it as Opus would emit noise. Drop it.
                self._count_dave('dave_skipped')
                self._maybe_log_dave()
                self._last_seq = packet.sequence
                self._last_ts = packet.timestamp
                return VoiceData(packet, None, pcm=b'')

        if not self.sink.wants_opus():
            packet, pcm = self._decode_packet(packet)

        data = VoiceData(packet, member, pcm=pcm)
        self._last_seq = packet.sequence
        self._last_ts = packet.timestamp

        return data

    def _dave_can_decrypt(self, session, user_id: int) -> bool:
        """davey USAGE.md decrypt gating: the session must be ready,
        and either the call itself is E2EE-ready or this sender is
        allowed to pass unencrypted frames through (late packets
        across a downgrade/upgrade). Never raises."""
        if not getattr(session, 'ready', False):
            return False
        conn = self.vc._connection
        dave_ready = (
            getattr(conn, 'dave_protocol_version', 0) != 0
            and not getattr(conn, 'dave_downgraded', False)
            and getattr(session, 'ready', False)
        )
        if dave_ready:
            return True
        try:
            return bool(session.can_passthrough(user_id))
        except Exception:
            return False

    def _count_dave(self, name: str) -> None:
        reader = getattr(self.router, 'reader', None)
        if reader is not None and hasattr(reader, name):
            setattr(reader, name, getattr(reader, name, 0) + 1)

    def _maybe_log_dave(self) -> None:
        # One summary line per 10 s at most: undecryptable packets
        # arrive at ~50/s while a session establishes, and must not
        # flood the log — but silence would hide a dead session.
        reader = getattr(self.router, 'reader', None)
        if reader is None:
            return
        now = time.monotonic()
        if now - self._dave_log_at < 10.0:
            return
        self._dave_log_at = now
        log.warning(
            "DAVE packets dropped/skipped (ok=%s dropped=%s skipped=%s failures=%s)",
            getattr(reader, 'dave_ok', 0),
            getattr(reader, 'dave_dropped', 0),
            getattr(reader, 'dave_skipped', 0),
            getattr(reader, 'dave_failures', 0),
        )

    def _decode_packet(self, packet: AudioPacket) -> Tuple[AudioPacket, bytes]:
        assert self._decoder is not None

        # Decode as per usual
        if packet:
            try:
                pcm = self._decoder.decode(packet.decrypted_data, fec=False)
            except:
                pcm = self._decoder.decode(None, fec=False)
            return packet, pcm

        # Fake packet, need to check next one to use fec
        next_packet = self._buffer.peek_next()

        if next_packet is not None:
            nextdata: bytes = next_packet.decrypted_data  # type: ignore

            log.debug(
                "Generating fec packet: fake=%s, fec=%s",
                packet.sequence,
                next_packet.sequence,
            )
            pcm = self._decoder.decode(nextdata, fec=True)

        # Need to drop a packet
        else:
            pcm = self._decoder.decode(None, fec=False)

        return packet, pcm
