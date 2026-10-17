"""Random search: reproducible trials, run reuse, joint ranking and the selection rule."""
from dataclasses import replace

import pytest

from rl.experiment_store import read_json, write_json
from rl.tuning import SEARCHES, rank, round_sig, sample_trials


def test_trials_are_reproducible_from_the_sampler_seed():
    trials = sample_trials(SEARCHES["ppo_mlp"])
    assert trials[0] == {} and len(trials) == 13 and trials == sample_trials(SEARCHES["ppo_mlp"])
    # Locked: these are the trials the report lists. Changing the sampler changes the experiment.
    assert trials[1] == {"learning_rate": 6.8e-05, "ent_coef": 0.0083, "n_steps": 512}
    assert trials[12] == {"learning_rate": 0.00022, "ent_coef": 0.00079, "n_steps": 1024}
    assert sample_trials(SEARCHES["connectome"])[2] == {"learning_rate": 0.0028, "ent_coef": 0.034, "n_steps": 2048}
    assert sample_trials(SEARCHES["dqn_mlp"])[1]["dqn_target_update_interval"] == 250
    for search in SEARCHES.values():
        for trial in sample_trials(search)[1:]:
            for value in trial.values():   # plain Python numbers, floats rounded to two significant figures
                assert type(value) in (int, float) and (type(value) is int or value == round_sig(value))


def test_ranking_is_joint_and_the_default_wins_ties():
    search = SEARCHES["connectome"]   # two agents, two seeds
    scores = {0: {"ppo_bio": [0.8, 0.8], "ppo_random_graph": [0.8, 0.8]},
              1: {"ppo_bio": [1.0, 1.0], "ppo_random_graph": [0.6, 0.6]},    # same mean as the default
              2: {"ppo_bio": [0.9, 0.9], "ppo_random_graph": [0.9, 0.9]},
              3: {"ppo_bio": [1.0, 1.0], "ppo_random_graph": [1.0]}}         # one seed missing
    ranked = rank(scores, search)
    assert [r["trial"] for r in ranked] == [2, 0, 1, 3]
    assert ranked[0]["score"] == pytest.approx(0.9) and not ranked[-1]["complete"]


def test_existing_runs_are_reused_and_selection_reads_them(tmp_path, monkeypatch):
    import experiments.train_ppo as train_ppo
    import experiments.tune as tune
    from rl.tuning import Search

    monkeypatch.setattr(train_ppo, "RUNS", tmp_path)
    monkeypatch.setattr(tune, "RUNS", tmp_path)
    monkeypatch.setattr(tune, "ROOT", tmp_path)
    search = replace(SEARCHES["ppo_mlp"], name="test", trials=1, seeds=(0,), tuning_steps=2048)
    planned = tune.plan(search, search.seeds, search.tuning_steps)
    assert len(planned) == 2 and tune.match(planned[0], tune.existing_runs()) is None

    # A run made by hand with the same configuration counts, whatever its label.
    directory = train_ppo.create_run(planned[1]["settings"], planned[1]["arena"], experiment="by_hand")
    assert tune.match(planned[1], tune.existing_runs())["status"] == "queued"
    state = read_json(directory / "status.json")
    state.update(status="completed", evaluation={"ppo_stochastic": {"success_rate": 0.7, "poison_rate": 0.1}})
    write_json(directory / "status.json", state)
    table, _ = tune.scores(search)
    assert table == {0: {"ppo_mlp": []}, 1: {"ppo_mlp": [0.7]}}
    assert tune.select(search) is None                      # trial 0 still missing: no winner yet
    assert (tmp_path / "data" / "results" / "tune_test" / "ranking.md").is_file()


def test_runs_whose_owner_process_is_gone_count_as_interrupted(tmp_path, monkeypatch):
    import experiments.train_ppo as train_ppo
    import experiments.tune as tune

    monkeypatch.setattr(train_ppo, "RUNS", tmp_path)
    monkeypatch.setattr(tune, "RUNS", tmp_path)
    search = replace(SEARCHES["ppo_mlp"], name="test", trials=0, seeds=(0,), tuning_steps=2048)
    item = tune.plan(search, search.seeds, search.tuning_steps)[0]
    by_hand = train_ppo.create_run(item["settings"], item["arena"], experiment="by_hand")
    assert tune.match(item, tune.existing_runs())["status"] == "queued"     # no owner: left alone
    (by_hand / tune.OWNER).write_text("4242")
    monkeypatch.setattr(tune, "process_alive", lambda pid: pid != 4242)
    assert tune.match(item, tune.existing_runs()) is None                    # owner gone: train it again
