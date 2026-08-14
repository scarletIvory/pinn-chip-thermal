from src.utils import environment_record


def test_environment_record_includes_reproducibility_versions() -> None:
    record = environment_record()

    for key in (
        "python=",
        "platform=",
        "git_commit=",
        "torch=",
        "numpy=",
        "scipy=",
        "matplotlib=",
        "pandas=",
        "pyyaml=",
        "psutil=",
    ):
        assert key in record
