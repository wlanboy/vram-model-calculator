import struct

from vram_model_calculator.gguf_checker import (
    GGUF_MAGIC,
    ScanReport,
    _check_header,
    check_file,
    check_shard_group,
    main,
)


def write_header(path, magic=GGUF_MAGIC, version=3, extra=b""):
    path.write_bytes(magic + struct.pack("<I", version) + extra)


def write_single_tensor_gguf(path, type_id, n_elements, data_bytes):
    """Minimal GGUF v3 file with one 1-D tensor of a raw type ID, written by
    hand because GGUFWriter only accepts types the installed gguf lib knows."""
    name = b"blk.0.ffn_up.weight"
    head = GGUF_MAGIC + struct.pack("<IQQ", 3, 1, 0)
    head += struct.pack("<Q", len(name)) + name
    head += struct.pack("<IQIQ", 1, n_elements, type_id, 0)
    head += b"\x00" * (-len(head) % 32)
    path.write_bytes(head + b"\x01" * data_bytes)


class TestCheckHeader:
    def test_unreadable_file(self, tmp_path):
        missing = tmp_path / "nope.gguf"
        err = _check_header(str(missing))
        assert err is not None
        assert "nicht lesbar" in err

    def test_too_short(self, tmp_path):
        f = tmp_path / "short.gguf"
        f.write_bytes(b"GG")
        err = _check_header(str(f))
        assert err is not None
        assert "zu kurz" in err

    def test_bad_magic(self, tmp_path):
        f = tmp_path / "bad.gguf"
        write_header(f, magic=b"NOPE")
        err = _check_header(str(f))
        assert err is not None
        assert "Ungültige Magic-Bytes" in err

    def test_unsupported_version(self, tmp_path):
        f = tmp_path / "oldver.gguf"
        write_header(f, version=99)
        err = _check_header(str(f))
        assert err is not None
        assert "Nicht unterstützte GGUF-Version" in err

    def test_valid_header_returns_none(self, tmp_path):
        f = tmp_path / "ok.gguf"
        write_header(f, version=3)
        assert _check_header(str(f)) is None

    def test_supported_version_2(self, tmp_path):
        f = tmp_path / "ok2.gguf"
        write_header(f, version=2)
        assert _check_header(str(f)) is None


class TestCheckFile:
    def test_file_not_found(self, tmp_path):
        result = check_file(str(tmp_path / "missing.gguf"))
        assert result["status"] == "corrupt"
        assert "nicht gefunden" in result["reason"]

    def test_bad_header_reported_as_corrupt(self, tmp_path):
        f = tmp_path / "bad.gguf"
        write_header(f, magic=b"NOPE")
        result = check_file(str(f))
        assert result["status"] == "corrupt"

    def test_valid_header_but_unparseable_body_is_corrupt(self, tmp_path):
        f = tmp_path / "garbage.gguf"
        write_header(f, version=3, extra=b"not real gguf metadata")
        result = check_file(str(f))
        assert result["status"] in ("corrupt", "incomplete")


class TestCheckFileNewQuantTypes:
    # Q2_0 (ID 42): 64 elements per 18-byte block; not in gguf==0.19.0.
    def test_type_known_only_to_llama_cpp_master_is_checked(self, tmp_path):
        f = tmp_path / "q2_0.gguf"
        write_single_tensor_gguf(f, 42, 128, 36)
        result = check_file(str(f))
        assert result["status"] == "ok"
        assert result["n_tensors"] == 1

    def test_truncated_file_with_new_type_is_incomplete(self, tmp_path):
        f = tmp_path / "q2_0.gguf"
        write_single_tensor_gguf(f, 42, 128, 20)
        result = check_file(str(f))
        assert result["status"] == "incomplete"

    def test_unknown_type_is_unsupported_not_corrupt(self, tmp_path):
        f = tmp_path / "future.gguf"
        write_single_tensor_gguf(f, 999, 128, 64)
        result = check_file(str(f))
        assert result["status"] == "unsupported"
        assert result["tensor_type"] == 999


class TestCheckShardGroup:
    def test_all_shards_present(self):
        paths = [f"model-0000{i}-of-00003.gguf" for i in (1, 2, 3)]
        result = check_shard_group(paths)
        assert result["status"] == "ok"
        assert result["total_shards"] == 3

    def test_missing_shard_detected(self):
        paths = ["model-00001-of-00003.gguf", "model-00003-of-00003.gguf"]
        result = check_shard_group(paths)
        assert result["status"] == "incomplete"
        assert "[2]" in result["reason"]

    def test_no_shard_paths_is_corrupt(self):
        result = check_shard_group(["model.gguf"])
        assert result["status"] == "corrupt"


class TestScanReport:
    def test_partitions_by_status(self):
        report = ScanReport()
        report.add({"status": "ok"}, "a.gguf")
        report.add({"status": "incomplete", "reason": "missing bytes"}, "b.gguf")
        report.add({"status": "corrupt", "reason": "bad magic"}, "c.gguf")

        assert report.ok == ["a.gguf"]
        assert report.incomplete == [("b.gguf", "missing bytes")]
        assert report.corrupt == [("c.gguf", "bad magic")]
        assert report.has_problems is True

    def test_unsupported_is_listed_but_no_problem(self):
        report = ScanReport()
        report.add({"status": "unsupported", "reason": "Tensor-Typ 999"}, "a.gguf")
        assert report.unsupported == [("a.gguf", "Tensor-Typ 999")]
        assert report.has_problems is False

    def test_no_problems_when_all_ok(self):
        report = ScanReport()
        report.add({"status": "ok"}, "a.gguf")
        assert report.has_problems is False


class TestRun:
    def test_no_files_returns_1(self, tmp_path, capsys):
        assert main([str(tmp_path)]) == 1
        assert "Keine GGUF-Dateien" in capsys.readouterr().out

    def test_uppercase_extension_is_checked(self, tmp_path, capsys):
        write_header(tmp_path / "MODEL.GGUF", magic=b"XXXX")
        assert main([str(tmp_path)]) == 1
        assert "MODEL.GGUF" in capsys.readouterr().out
