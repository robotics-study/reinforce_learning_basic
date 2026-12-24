from __future__ import annotations

from rl.envs.boardgame import GAMES, BoardGame, Solver


def test_lines_of_a_board() -> None:
    assert len(GAMES["tictactoe"].lines) == 8
    assert len(GAMES["connect4"].lines) == 4 + 4 + 2


def test_moves_alternate_and_lines_win() -> None:
    game = GAMES["tictactoe"]
    cells = game.start()
    for action in (0, 3, 1, 4, 2):
        assert game.result(cells) is None
        cells = game.play(cells, action)
    assert cells == [1, 1, 1, -1, -1, 0, 0, 0, 0]
    assert game.result(cells) == 1
    assert game.legal(cells) == [5, 6, 7, 8]


def test_full_board_without_a_line_is_a_draw() -> None:
    assert GAMES["tictactoe"].result([1, -1, 1, 1, -1, -1, -1, 1, 1]) == 0


def test_gravity_stacks_stones() -> None:
    game = GAMES["connect4"]
    cells = game.start()
    for _ in range(4):
        cells = game.play(cells, 2)
    assert [cells[2 + 4 * r] for r in range(4)] == [-1, 1, -1, 1]
    assert game.legal(cells) == [0, 1, 3]


def test_solver_knows_tictactoe() -> None:
    game = GAMES["tictactoe"]
    solver = Solver(game)
    assert solver.value(game.start()) == 0
    assert len(solver.values) == 5478  # all reachable positions
    # X in opposite corners, O in the centre: O must answer on an edge.
    values = solver.action_values([1, 0, 0, 0, -1, 0, 0, 0, 1])
    assert values == {1: 0, 2: -1, 3: 0, 5: 0, 6: -1, 7: 0}


def test_first_player_wins_connect_three() -> None:
    game = BoardGame(3, 4, 3, gravity=True)
    assert Solver(game).value(game.start()) == 1
