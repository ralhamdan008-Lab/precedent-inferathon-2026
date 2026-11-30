from io import BytesIO
import zlib

from urllib3.response import HTTPResponse


def test_rejected_decode_mode_switch_does_not_consume_buffered_response_data():
    fp = BytesIO(zlib.compress(b"foobarbaz"))
    response = HTTPResponse(
        fp,
        headers={"content-encoding": "deflate"},
        preload_content=False,
    )
    assert response.read(3) == b"foo"

    decoded = response._decode(
        response._raw_read(),
        decode_content=True,
        flush_decoder=False,
        max_length=3,
    )
    assert decoded == b"bar"
    response._decoded_buffer.put(decoded)
    position = fp.tell()

    rejected = False
    try:
        response.read(1, decode_content=False)
    except RuntimeError:
        rejected = True

    assert rejected, "switching to decode_content=False must raise RuntimeError"
    assert fp.tell() == position, "rejected decode-mode switch must not consume raw response bytes"
    assert response.read() == b"barbaz"
