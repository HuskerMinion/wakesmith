"""Known failure causes read from a job's log (assistant.quick_causes)."""

from wakesmith.assistant import quick_causes


def titles(text):
    return [q["title"] for q in quick_causes(text)]


OOM = "The system ran out of memory and stopped the job"
CRASH = "A library inside the job crashed"


def test_killed_alone_is_memory():
    assert titles("Killed") == [OOM]
    assert titles("step 400\nKilled\n") == [OOM]


def test_killed_inside_a_source_line_is_not_memory():
    # a traceback quoting wakesmith's own source must not read as the kernel killing the job
    log = (
        "best: step 8500, average_viable_recall = 0.8463\n"
        "    restore_model(p)  # a killed run moved the model aside: it's the model\n"
        "free(): double free detected in tcache 2\n"
        "Stage result: microWakeWord training failed (exit -6).\n"
    )
    assert titles(log) == [CRASH]


def test_native_crashes():
    assert titles("Segmentation fault (core dumped)") == [CRASH]
    assert titles("microWakeWord training failed (exit -11)") == [CRASH]
    assert CRASH not in titles("exit -9")


def test_killed_after_a_progress_line():
    assert titles("step 400/1000 37%\rKilled\n") == [OOM]


def test_shell_kill_reports_and_allocation_failures_are_memory():
    assert titles("bash: line 1: 12345 Killed                  python train.py") == [OOM]
    assert titles("/bin/sh: 1: Killed") == [OOM]
    log = "terminate called after throwing an instance of 'std::bad_alloc'\n(exit -6)\n"
    assert titles(log)[0] == OOM  # memory first; the crash it caused is listed after


def test_a_count_of_killed_things_is_not_memory():
    assert OOM not in titles("logging 3 killed workers")
