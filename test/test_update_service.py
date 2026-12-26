import _bootstrap  # noqa: F401, I001
import builtins
import importlib.util
from desktop_qt_ui.core import git_update_helpers
from services import update_service
from services.update_service import UpdateInfo, compare_versions

ROOT = _bootstrap.ROOT


def _load_maintenance_launcher():
    path = ROOT / "packaging" / "launch.py"
    spec = importlib.util.spec_from_file_location("maintenance_launch_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


maintenance_launch = _load_maintenance_launcher()



def test_compare_versions_handles_v_prefix_and_missing_patch_parts():
    assert compare_versions("v2.2.11", "2.2.10") == 1
    assert compare_versions("2.2", "v2.2.0") == 0
    assert compare_versions("2.1.99", "2.2") == -1


def test_git_commands_use_no_window_creation_flags_and_disable_prompts(monkeypatch, tmp_path):
    captured = {}

    def fake_run(args, **kwargs):
        captured.update(kwargs)
        return git_update_helpers.subprocess.CompletedProcess(args, 0, "ok\n", "")

    monkeypatch.setattr(git_update_helpers.subprocess, "run", fake_run)
    monkeypatch.setattr(git_update_helpers, "_GIT_CREATION_FLAGS", 0x08000000)

    assert git_update_helpers.git_output(tmp_path, ["status"], executable="git") == "ok"
    assert captured["creationflags"] == 0x08000000
    assert captured["env"]["GIT_TERMINAL_PROMPT"] == "0"
    assert captured["env"]["GCM_INTERACTIVE"] == "Never"


def test_update_info_reports_only_newer_release_as_available():
    newer = UpdateInfo("2.2.10", "2.2.11", "https://example.test", "", "")
    same = UpdateInfo("2.2.10", "2.2.10", "https://example.test", "", "")
    unknown = UpdateInfo("unknown", "unknown", "https://example.test", "", "")
    assert newer.is_update_available
    assert not same.is_update_available
    assert not unknown.is_update_available


def test_update_info_reports_remote_commit_gap_without_version_change():
    info = UpdateInfo(
        "2.2.10",
        "2.2.10",
        "https://example.test/commit/remote",
        "",
        "",
        current_commit="local",
        latest_commit="remote",
        commits_behind=2,
    )
    assert info.is_update_available


def test_fetch_latest_release_reads_matching_remote_changelog(monkeypatch):
    requested_files = []

    def fake_remote_file(_root, _branch, relative_path, **_kwargs):
        requested_files.append(relative_path)
        return {
            "packaging/VERSION": "v2.2.10",
            "doc/CHANGELOG_v2.2.10.md": "# v2.2.10 更新日志\n\n- 修复更新流程",
        }[relative_path]

    monkeypatch.setattr(update_service, "git_executable", lambda _root: "git")
    monkeypatch.setattr(
        update_service, "current_commit", lambda _root, **_kwargs: "local-commit"
    )
    monkeypatch.setattr(update_service, "fetch_origin", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(
        update_service,
        "remote_commit",
        lambda _root, _branch, **_kwargs: "remote-commit",
    )
    monkeypatch.setattr(update_service, "remote_file", fake_remote_file)
    monkeypatch.setattr(update_service, "commits_behind", lambda *_args, **_kwargs: 1)

    info = update_service.fetch_latest_release("2.2.9", branch="main")

    assert requested_files == [
        "packaging/VERSION",
        "doc/CHANGELOG_v2.2.10.md",
    ]
    assert info.release_notes.startswith("# v2.2.10 更新日志")
    assert info.release_url == (
        "https://github.com/hgmzhn/manga-translator-ui/releases/tag/v2.2.10"
    )


def test_launch_update_maintenance_passes_confirmed_branch_without_environment_flags(
    monkeypatch,
):
    captured = {}

    def fake_popen(args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return object()

    monkeypatch.setattr(update_service.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(update_service.sys, "platform", "win32")

    assert update_service.launch_update_maintenance("beta")
    assert captured["args"][-3:] == ["--auto-update", "--branch", "beta"]
    assert "env" not in captured["kwargs"]


def test_automatic_full_update_skips_confirmation(monkeypatch):
    dependency_updates = []
    monkeypatch.setattr(
        maintenance_launch,
        "check_all_updates",
        lambda: (False, True, None, None, None, ["example-package"]),
    )
    monkeypatch.setattr(
        maintenance_launch,
        "update_runtime_dependencies",
        lambda args, req_file, missing: dependency_updates.append(missing) or True,
    )
    monkeypatch.setattr(
        builtins,
        "input",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("automatic update prompted for confirmation")
        ),
    )

    args = type("Args", (), {"requirements": "auto"})()
    assert maintenance_launch.run_full_update(args, automatic=True)
    assert dependency_updates == [["example-package"]]


def test_restart_desktop_ui_uses_current_maintenance_interpreter(monkeypatch):
    captured = {}

    def fake_popen(args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return object()

    monkeypatch.setattr(maintenance_launch.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(maintenance_launch.sys, "platform", "win32")

    assert maintenance_launch.restart_desktop_ui()
    assert captured["args"] == [
        maintenance_launch.sys.executable,
        str(maintenance_launch.PATH_ROOT / "desktop_qt_ui" / "main.py"),
    ]
    assert captured["kwargs"]["cwd"] == maintenance_launch.PATH_ROOT
    assert captured["kwargs"]["creationflags"] & maintenance_launch.subprocess.DETACHED_PROCESS


def test_automatic_maintenance_restarts_after_update(monkeypatch):
    events = []
    monkeypatch.setattr(maintenance_launch, "init_language", lambda: None)
    monkeypatch.setattr(
        maintenance_launch,
        "run_full_update",
        lambda _args, automatic=False: events.append(("update", automatic)) or True,
    )
    monkeypatch.setattr(
        maintenance_launch,
        "restart_desktop_ui",
        lambda: events.append(("restart", True)) or True,
    )

    maintenance_launch.maintenance_menu(automatic=True)

    assert events == [("update", True), ("restart", True)]


# --- review 2026-11-24 B1: the update took the program off its branch (local/main) ---------------

from test_agents_page import app  # noqa: E402, F401  (one QApplication for the session)


def _git(monkeypatch, branch, detached, ahead):
    monkeypatch.setattr(git_update_helpers, "current_branch", lambda _root, **_kw: (branch, detached))
    monkeypatch.setattr(git_update_helpers, "git_output",
                        lambda _root, args, **_kw: str(ahead) if args[:2] == ["rev-list", "--count"] else None)


def test_the_update_knows_what_it_would_take_out_of_the_program(monkeypatch, tmp_path):
    _git(monkeypatch, "local/main", False, 97)
    assert git_update_helpers.local_work(tmp_path, "main") == git_update_helpers.LocalWork("local/main", 97, "main")
    _git(monkeypatch, "main", False, 3)  # the update resets main over its own commits
    assert git_update_helpers.local_work(tmp_path, "main") == git_update_helpers.LocalWork("", 3, "main")
    _git(monkeypatch, "main", False, 0)
    assert git_update_helpers.local_work(tmp_path, "main") is None
    _git(monkeypatch, "v3.0.4", True, 0)  # a release tag
    assert git_update_helpers.local_work(tmp_path, "main") is None
    assert UpdateInfo("3.0.4", "3.0.5", "", "", "", local_branch="local/main", local_commits=97).keeps_local_work
    assert not UpdateInfo("3.0.4", "3.0.5", "", "", "").keeps_local_work


def test_the_desktop_does_not_offer_an_update_that_takes_the_programs_branch(monkeypatch, app):  # noqa: F811
    from PyQt6.QtWidgets import QPushButton
    from ui.main_page.pages.about_page import UpdateDialog
    from ui.main_page.view import MainView

    t = lambda key, **kw: " ".join([key] + [f"{k}={v}" for k, v in sorted(kw.items())])  # noqa: E731
    info = UpdateInfo("3.0.4", "3.0.4", "", "", "", current_commit="a", latest_commit="b", commits_behind=2,
                      local_branch="local/main", local_commits=97, update_branch="main")
    started = []
    dialog = UpdateDialog(info, t, None, on_update=lambda: started.append(True) or True)
    buttons = [b.text() for b in dialog.findChildren(QPushButton)]
    assert "Update Now" not in buttons and "Open Release Page" in buttons
    assert dialog.local_work_label.text() == "Update Local Work Branch branch=local/main count=97 target=main"
    plain = UpdateDialog(UpdateInfo("3.0.4", "3.0.5", "", "", ""), t, None, on_update=lambda: True)
    assert "Update Now" in [b.text() for b in plain.findChildren(QPushButton)]
    dialog.deleteLater()
    plain.deleteLater()

    statuses = []
    view = type("View", (), {"_latest_update_info": info, "_update_branch": None,
                             "_set_about_update_status": lambda self, key, **kw: statuses.append(key)})()
    monkeypatch.setattr("ui.main_page.view.launch_update_maintenance", lambda *_a: started.append(True) or True)
    assert MainView.start_update_maintenance(view) is False
    assert started == [] and statuses == ["Update Keeps Local Work Status"]


def test_a_version_of_its_own_is_not_told_to_update_at_every_start():
    from ui.main_page.view import MainView

    def shown(auto, **fields):
        info = UpdateInfo("3.0.4", "3.0.4", "", "", "", commits_behind=90, update_branch="main", **fields)
        statuses, dialogs = [], []
        view = type("View", (), {"_update_check_in_progress": False, "app_version": "3.0.4", "_update_branch": "main",
                                 "_refresh_about_page_texts": lambda self: None,
                                 "_set_about_update_status": lambda self, key, **kw: statuses.append(key),
                                 "_show_update_dialog": lambda self, got: dialogs.append(got),
                                 "update_checker": type("C", (), {"check": lambda self, *a, **kw: None})()})()
        MainView.check_for_updates(view, auto)
        MainView._on_update_check_finished(view, info)
        assert statuses[-1] == "Commit Update Available Status"  # the About page always says it
        return bool(dialogs)

    assert not shown(True, local_branch="local/main", local_commits=200)
    assert not shown(True, local_commits=3)
    assert shown(False, local_branch="local/main", local_commits=200)  # "Check for Updates" was clicked
    assert shown(True)  # an ordinary install is told as before
    assert shown(True, local_changes=("dict/pre_dict.txt",))  # it can update once the file is copied


def test_the_launcher_does_not_take_the_programs_branch_without_a_typed_yes(monkeypatch):
    work = git_update_helpers.LocalWork("local/main", 97, "main")
    monkeypatch.setattr(maintenance_launch, "local_work", lambda _root, _branch, **_kw: work)
    monkeypatch.setattr(maintenance_launch, "ensure_git_safe_directory", lambda: None)
    monkeypatch.setattr(maintenance_launch, "git_fetch_with_mirror_prompt", lambda: True)
    monkeypatch.setattr(maintenance_launch, "get_update_branch", lambda: "main")
    checkouts = []
    monkeypatch.setattr(maintenance_launch.subprocess, "run", lambda args, **_kw: checkouts.append(args))
    monkeypatch.setattr(builtins, "input", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("asked")))
    # the desktop's update (automatic): not made, not asked
    assert maintenance_launch.update_code_force(skip_confirm=True, automatic=True) is False
    assert checkouts == []
    answers = iter(["y", "yes"])
    monkeypatch.setattr(builtins, "input", lambda *_a, **_kw: next(answers))
    assert maintenance_launch.keeps_local_work("main") is True  # "y" is not enough
    assert maintenance_launch.keeps_local_work("main") is False  # typed yes: the menu may go on
    monkeypatch.setattr(maintenance_launch, "local_work", lambda _root, _branch, **_kw: None)
    assert maintenance_launch.keeps_local_work("main", automatic=True) is False  # nothing to lose


# --- review 2026-11-26 P1-5: an uncommitted custom dictionary was overwritten by the update -------

def _repo(tmp_path):
    """``main`` one commit behind origin/main, nothing of its own: the update would be offered."""
    import shutil
    import subprocess

    git = git_update_helpers.git_executable(ROOT)
    if not shutil.which(git) and not __import__("os").path.exists(git):
        import pytest

        pytest.skip("no git")

    def run(*args):
        subprocess.run([git, "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=tmp_path, check=True,
                       capture_output=True)

    run("init", "-q", "-b", "main")
    (tmp_path / "dict").mkdir()
    (tmp_path / "dict" / "pre_dict.txt").write_text("a\n", encoding="utf-8")
    (tmp_path / ".gitignore").write_text("x\n", encoding="utf-8")
    run("add", "-A")
    run("commit", "-q", "-m", "one")
    (tmp_path / "README.md").write_text("new\n", encoding="utf-8")
    run("add", "-A")
    run("commit", "-q", "-m", "two")
    run("update-ref", "refs/remotes/origin/main", "HEAD")
    run("reset", "-q", "--hard", "HEAD~1")
    return git, run


def test_the_update_sees_a_custom_dictionary_not_committed(tmp_path):
    git, run = _repo(tmp_path)
    assert git_update_helpers.commits_behind(tmp_path, "main", executable=git) == 1
    assert git_update_helpers.local_work(tmp_path, "main", executable=git) is None  # clean: offered
    (tmp_path / ".gitignore").unlink()  # removed by the maintenance tool after each update: not listed
    assert git_update_helpers.local_work(tmp_path, "main", executable=git) is None
    (tmp_path / "dict" / "pre_dict.txt").write_text("my words\n", encoding="utf-8")
    work = git_update_helpers.local_work(tmp_path, "main", executable=git)
    assert work == git_update_helpers.LocalWork("", 0, "main", ("dict/pre_dict.txt",))
    run("add", "dict/pre_dict.txt")  # staged: the same
    assert git_update_helpers.local_work(tmp_path, "main", executable=git).changed == ("dict/pre_dict.txt",)
    assert UpdateInfo("3.0.4", "3.0.4", "", "", "", commits_behind=1, local_changes=work.changed).keeps_local_work


def test_the_desktop_does_not_offer_an_update_over_uncommitted_changes(app):  # noqa: F811
    from PyQt6.QtWidgets import QPushButton
    from ui.main_page.pages.about_page import UpdateDialog

    t = lambda key, **kw: " ".join([key] + [f"{k}={v}" for k, v in sorted(kw.items())])  # noqa: E731
    info = UpdateInfo("3.0.4", "3.0.4", "", "", "", commits_behind=1, update_branch="main",
                      local_changes=("dict/pre_dict.txt",))
    dialog = UpdateDialog(info, t, None, on_update=lambda: True)
    assert "Update Now" not in [b.text() for b in dialog.findChildren(QPushButton)]
    assert dialog.local_work_label.text() == \
        "Update Local Work Changes count=1 files=dict/pre_dict.txt target=main"
    dialog.deleteLater()


def test_the_launcher_copies_the_changed_files_before_a_typed_yes_overwrites_them(monkeypatch, tmp_path):
    (tmp_path / "dict").mkdir()
    (tmp_path / "dict" / "pre_dict.txt").write_text("my words\n", encoding="utf-8")
    work = git_update_helpers.LocalWork("", 0, "main", ("dict/pre_dict.txt",))
    monkeypatch.setattr(maintenance_launch, "local_work", lambda _root, _branch, **_kw: work)
    monkeypatch.setattr(maintenance_launch, "PATH_ROOT", tmp_path)
    monkeypatch.setattr(builtins, "input", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("asked")))
    assert maintenance_launch.keeps_local_work("main", automatic=True) is True  # the desktop's: no update
    assert not (tmp_path / "update_backup").exists()
    monkeypatch.setattr(builtins, "input", lambda *_a, **_kw: "yes")
    assert maintenance_launch.keeps_local_work("main") is False
    copies = list((tmp_path / "update_backup").glob("*/dict/pre_dict.txt"))
    assert len(copies) == 1 and copies[0].read_text(encoding="utf-8") == "my words\n"
