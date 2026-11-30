from io import BytesIO
import zlib

from urllib3.response import HTTPResponse


def test_raw_deflate_body_is_not_truncated_at_eof_during_small_reads():
    payload = b"abc" * 2000
    compressor = zlib.compressobj(6, zlib.DEFLATED, -zlib.MAX_WBITS)
    encoded = compressor.compress(payload) + compressor.flush()
    response = HTTPResponse(
        BytesIO(encoded),
        headers={
            "content-encoding": "deflate",
            "content-length": str(len(encoded)),
        },
        preload_content=False,
    )

    actual = b"".join(iter(lambda: response.read(64), b""))
    assert actual == payload
