from agent.deep_q_network import DeepQNetwork, choose_rl_move
from heuristic.mcts import HeuristicConfig
from heuristic import choose_mcts_move
from environment.hex import HexEnv
from typing import Literal
import flet.canvas as cv
from math import sqrt
import flet as ft
import subprocess
import threading
import socket
import time
import os


class _Layout:

    cell_gap = 2
    cell_size = 54
    row_pitch = 48
    hex_radius = 27
    row_offset = 28
    main_spacing = 32
    status_space = 40
    view_padding = 28
    window_width = 914
    board_inset_x = 14
    board_inset_y = 10
    window_height = 450
    min_board_scale = 0.55
    left_panel_width = 330
    edge_stroke_width = 3
    board_card_padding = 20
    auto_turn_delay_seconds = 0.5
    auto_reset_delay_seconds = 5.0
    wsl_browser_delay_seconds = 1.0


class _FletSymbols:

    icons = getattr(ft, "Icons", None) or ft.icons
    colors = getattr(ft, "Colors", None) or ft.colors
    button = getattr(ft, "Button", ft.ElevatedButton)
    center = getattr(ft.alignment, "center", None) or ft.Alignment(0, 0)


class _PlayerModes:

    rl: Literal["rl"] = "rl"
    human: Literal["human"] = "human"
    labels: dict[Literal["human", "heuristic", "rl"], str] = {
        "rl": "強化学習",
        "human": "人",
        "heuristic": "ヒューリスティック",
    }
    heuristic: Literal["heuristic"] = "heuristic"
    modes_by_label: dict[str, Literal["human", "heuristic", "rl"]] = {
        "人": "human",
        "強化学習": "rl",
        "ヒューリスティック": "heuristic",
    }
    rule_explanation = (
        "赤は左から右、青は上から下に自分の色の道をつなげる。先につながった人の勝ち。"
    )


class HexGameView:

    """Flet user interface for Hex."""

    def __init__(
        self,
        page: ft.Page,
        rl_agent: DeepQNetwork | None = None,
        heuristic_config: HeuristicConfig | None = None,
    ) -> None:
        
        self.env: HexEnv = HexEnv(size=5)
        self.page: ft.Page = page
        self.rl_agent: DeepQNetwork | None = rl_agent
        self.board_scale: float = 1.0
        self.status_text: ft.Text = ft.Text(size=18, weight=ft.FontWeight.BOLD)
        self.board_column: ft.Column = ft.Column(
            spacing=-6,
            horizontal_alignment=ft.CrossAxisAlignment.START,
        )
        self.player_modes: dict[int, Literal["human", "heuristic", "rl"]] = {
            HexEnv.RED: _PlayerModes.human,
            HexEnv.BLUE: _PlayerModes.heuristic,
        }
        self.red_selector: ft.Control = self.create_player_selector("赤", HexEnv.RED)
        self.blue_selector: ft.Control = self.create_player_selector("青", HexEnv.BLUE)

        # Agent turns and automatic resets run in background threads.
        self.automation_lock: threading.Lock = threading.Lock()
        self.auto_reset_lock: threading.Lock = threading.Lock()
        self.board_container: ft.Container | None = None
        self.auto_reset_timer: threading.Timer | None = None
        self.heuristic_config: HeuristicConfig = heuristic_config or HeuristicConfig()
        self.automation_running: bool = False

    def _border(
        self,
        width: int | float,
        color: str
    ) -> object:

        if hasattr(ft.border, "all"):
            return ft.border.all(width, color)

        side = ft.border.BorderSide(width, color)
        
        return ft.border.Border(side, side, side, side)

    def _left_margin(
        self,
        value: int | float
    ) -> object:

        if hasattr(ft.margin, "only"):
            return ft.margin.only(left=value)
        
        return ft.margin.Margin(value, 0, 0, 0)

    def _parse_player_mode(
        self,
        value: object
    ) -> Literal["human", "heuristic", "rl"]:

        text = str(value)
        for mode in _PlayerModes.labels:
            if text == mode:
                return mode
        
        return _PlayerModes.modes_by_label.get(text, _PlayerModes.human)

    def _player_color(
        self,
        player: int
    ) -> str:
    
        if player == HexEnv.RED:
            return _FletSymbols.colors.RED_500
    
        return _FletSymbols.colors.BLUE_500

    def _text_spans(
        self,
        segments: list[tuple[str, str | None]],
    ) -> list[ft.TextSpan]:
    
        return [
            ft.TextSpan(text, style=ft.TextStyle(color=color))
            if color
            else ft.TextSpan(text)
            for text, color in segments
        ]

    def _set_text(
        self,
        segments: list[tuple[str, str | None]] | None,
        fallback: str,
        color: str = _FletSymbols.colors.GREY_900,
    ) -> None:
    
        self.status_text.color = color
    
        if segments and hasattr(ft, "TextSpan") and hasattr(ft, "TextStyle"):
            self.status_text.value = ""
            self.status_text.spans = self._text_spans(segments)
            return

        if hasattr(self.status_text, "spans"):
            self.status_text.spans = []
        self.status_text.value = fallback

    def _create_radio_option(
        self,
        mode: Literal["human", "heuristic", "rl"],
    ) -> ft.Radio:
    
        radio = ft.Radio()
        radio.value = mode
        radio.label = _PlayerModes.labels[mode]
    
        return radio

    def _create_rule_explanation(
        self
    ) -> ft.Control:
    
        segments: list[tuple[str, str | None]] = [
            ("赤", _FletSymbols.colors.RED_500),
            ("は左から右、", None),
            ("青", _FletSymbols.colors.BLUE_500),
            (
                "は上から下に自分の色の道をつなげる。"
                "先につながった人の勝ち。",
                None,
            ),
        ]

        if hasattr(ft, "TextSpan") and hasattr(ft, "TextStyle"):
            return ft.Text(
                spans=self._text_spans(segments),
                size=16,
                color=_FletSymbols.colors.GREY_900,
            )
        
        return ft.Text(
            _PlayerModes.rule_explanation,
            size=16,
            color=_FletSymbols.colors.GREY_900,
        )

    def build(
        self
    ) -> ft.View:
    
        self.page.title = "5x5 ヘックス"
        self.page.theme_mode = ft.ThemeMode.LIGHT
        self.set_window_size()
        self.page.on_resize = self.handle_resize

        restart_button = _FletSymbols.button(
            content="やり直す",
            icon=_FletSymbols.icons.REFRESH,
            on_click=self.reset_game,
        )

        self.update_board_scale()
        self.render_board()
        self.update_status()
        self.board_container = ft.Container(
            content=self.create_board_stack(),
            padding=_Layout.board_card_padding,
            bgcolor=_FletSymbols.colors.WHITE,
            border_radius=8,
            border=self._border(1, _FletSymbols.colors.GREY_300),
        )

        return ft.View(
            route="/",
            bgcolor=_FletSymbols.colors.GREY_100,
            padding=_Layout.view_padding,
            controls=[
                ft.Row(
                    controls=[
                        self.create_sidebar(restart_button),
                        self.create_game_area(),
                    ],
                    spacing=_Layout.main_spacing,
                    vertical_alignment=ft.CrossAxisAlignment.START,
                )
            ],
        )

    def create_sidebar(self, restart_button: ft.Control) -> ft.Container:
    
        return ft.Container(
            width=_Layout.left_panel_width,
            content=ft.Column(
                controls=[
                    ft.Text("ヘックス", size=28, weight=ft.FontWeight.BOLD),
                    ft.Container(height=12),
                    ft.Row(controls=[restart_button]),
                    ft.Container(height=10),
                    self.red_selector,
                    self.blue_selector,
                    ft.Container(height=12),
                    ft.Text("遊び方", size=15),
                    self._create_rule_explanation(),
                ],
                spacing=12,
                horizontal_alignment=ft.CrossAxisAlignment.START,
            ),
        )

    def create_game_area(
        self
    ) -> ft.Column:
    
        return ft.Column(
            controls=[
                self.status_text,
                self.board_container,
            ],
            spacing=16,
            horizontal_alignment=ft.CrossAxisAlignment.START,
        )

    def create_player_selector(
        self,
        label: str,
        player: int
    ) -> ft.Control:
    
        radio_options = ft.Column(
            controls=[
                self._create_radio_option(_PlayerModes.human),
                self._create_radio_option(_PlayerModes.rl),
                self._create_radio_option(_PlayerModes.heuristic),
            ],
            spacing=0,
        )

        group = ft.RadioGroup(radio_options)
        group.value = self.player_modes[player]
        group.on_change = (
            lambda event, selected_player=player: self.change_player_mode(
                event,
                selected_player,
            )
        )
    
        return ft.Column(
            controls=[
                ft.Text(
                    label,
                    size=12,
                    weight=ft.FontWeight.BOLD,
                    color=self._player_color(player),
                ),
                group,
            ],
            spacing=0,
        )

    def set_window_size(
        self
    ) -> None:
        
        if hasattr(self.page, "window"):
            self.page.window.width = _Layout.window_width
            self.page.window.height = _Layout.window_height
            return

        self.page.window_width = _Layout.window_width
        self.page.window_height = _Layout.window_height

    def handle_resize(
        self, 
        _event: ft.ControlEvent
    ) -> None:
    
        if not self.update_board_scale():
            return

        self.render_board()
        if self.board_container is not None:
            self.board_container.content = self.create_board_stack()
        self.page.update()

    def update_board_scale(
        self
    ) -> bool:
    
        page_width, page_height = self.current_page_size()
        available_width = (
            page_width
            - 2 * _Layout.view_padding
            - _Layout.left_panel_width
            - _Layout.main_spacing
            - 2 * _Layout.board_card_padding
        )
        available_height = (
            page_height
            - 2 * _Layout.view_padding
            - _Layout.status_space
            - 16
            - 2 * _Layout.board_card_padding
        )
        scale = max(
            _Layout.min_board_scale,
            min(
                available_width / self.base_board_width(),
                available_height / self.base_board_height(),
            ),
        )
        scale = round(scale, 3)
        if abs(scale - self.board_scale) < 0.01:
            return False

        self.board_scale = scale

        return True

    def current_page_size(
        self
    ) -> tuple[float, float]:
    
        width = getattr(self.page, "width", None)
        height = getattr(self.page, "height", None)

        if not width or not height:
            if hasattr(self.page, "window"):
                width = width or getattr(self.page.window, "width", None)
                height = height or getattr(self.page.window, "height", None)
            else:
                width = width or getattr(self.page, "window_width", None)
                height = height or getattr(self.page, "window_height", None)

        return float(width or _Layout.window_width), float(
            height or _Layout.window_height
        )

    def scaled(
        self,
        value: int | float
    ) -> float:
    
        return value * self.board_scale

    def cell_size(
        self
    ) -> float:
    
        return self.scaled(_Layout.cell_size)

    def cell_gap(
        self
    ) -> float:

        return self.scaled(_Layout.cell_gap)

    def hex_radius(
        self
    ) -> float:

        return self.scaled(_Layout.hex_radius)

    def row_offset(
        self
    ) -> float:

        return self.scaled(_Layout.row_offset)

    def row_pitch(
        self
    ) -> float:

        return self.scaled(_Layout.row_pitch)

    def board_inset_x(
        self
    ) -> float:

        return self.scaled(_Layout.board_inset_x)

    def board_inset_y(
        self
    ) -> float:

        return self.scaled(_Layout.board_inset_y)

    def edge_stroke_width(
        self
    ) -> float:

        return self.scaled(_Layout.edge_stroke_width)

    def base_board_width(
        self
    ) -> int:
    
        return (
            2 * _Layout.board_inset_x
            + (self.env.size - 1) * _Layout.row_offset
            + self.env.size * _Layout.cell_size
            + (self.env.size - 1) * _Layout.cell_gap
        )

    def base_board_height(
        self
    ) -> int:
    
        return (
            2 * _Layout.board_inset_y
            + (self.env.size - 1) * _Layout.row_pitch
            + _Layout.cell_size
        )

    def reset_game_state(
        self
    ) -> None:
    
        self.env.reset()
        self.refresh_game()

    def refresh_game(
        self
    ) -> None:
    
        self.render_board()
        self.update_status()
        self.page.update()

    def reset_game(
        self,
        _event: ft.ControlEvent | None = None
    ) -> None:
    
        self.cancel_auto_reset()
        self.reset_game_state()
        self.start_automated_turns()

    def change_player_mode(
        self,
        event: ft.ControlEvent,
        player: int
    ) -> None:
    
        self.cancel_auto_reset()
        selected_value = getattr(event.control, "value", None)
        if selected_value is None:
            selected_value = getattr(event, "data", None)
        self.player_modes[player] = self._parse_player_mode(selected_value)
        self.refresh_game()
        self.start_automated_turns()

    def both_players_are_automated(
        self
    ) -> bool:
    
        return all(
            self.player_modes[player] != _PlayerModes.human
            for player in (HexEnv.RED, HexEnv.BLUE)
        )

    def cancel_auto_reset(
        self
    ) -> None:
    
        with self.auto_reset_lock:
            if self.auto_reset_timer is None:
                return

            self.auto_reset_timer.cancel()
            self.auto_reset_timer = None

    def schedule_auto_reset_if_needed(
        self,
        finished: bool
    ) -> None:
    
        if not finished or not self.both_players_are_automated():
            self.cancel_auto_reset()
            return

        with self.auto_reset_lock:
            if self.auto_reset_timer is not None:
                return

            self.auto_reset_timer = threading.Timer(
                _Layout.auto_reset_delay_seconds,
                self.auto_reset_game,
            )
            self.auto_reset_timer.daemon = True
            self.auto_reset_timer.start()

    def auto_reset_game(
        self
    ) -> None:
    
        with self.auto_reset_lock:
            self.auto_reset_timer = None

        if not self.env.is_game_over() or not self.both_players_are_automated():
            return

        self.reset_game_state()
        self.start_automated_turns()

    def handle_cell_click(
        self,
        row: int,
        col: int
    ) -> None:
    
        player = self.env.current_player
        if self.player_modes[player] != _PlayerModes.human:
            return

        if not self.env.is_legal_move(row, col):
            return

        self.env.step(row, col, player)
        self.refresh_game()
        self.start_automated_turns()

    def start_automated_turns(
        self
    ) -> None:
    
        with self.automation_lock:
            if self.automation_running:
                return
            if self.env.is_game_over():
                return
            player = self.env.current_player
            if self.player_modes[player] == _PlayerModes.human:
                return
            self.automation_running = True

        threading.Thread(target=self.play_automated_turns, daemon=True).start()

    def play_automated_turns(
        self
    ) -> None:
    
        try:
            while not self.env.is_game_over():
                player = self.env.current_player
                if self.player_modes[player] == _PlayerModes.human:
                    return

                time.sleep(_Layout.auto_turn_delay_seconds)

                if self.env.is_game_over():
                    return
                player = self.env.current_player
                if self.player_modes[player] == _PlayerModes.human:
                    return

                move = self.choose_move(player)
                if move is None:
                    return

                self.env.step(*move, player)
                self.refresh_game()
        finally:
            with self.automation_lock:
                self.automation_running = False

            if (
                not self.env.is_game_over()
                and self.player_modes[self.env.current_player] != _PlayerModes.human
            ):
                self.start_automated_turns()

    def choose_move(
        self,
        player: int
    ) -> tuple[int, int] | None:
    
        mode = self.player_modes[player]
        if mode == _PlayerModes.rl:
            return choose_rl_move(self.env, self.rl_agent, player)
        if mode == _PlayerModes.heuristic:
            return choose_mcts_move(
                self.env,
                player,
                iterations=self.heuristic_config.mcts_iterations,
            )
    
        return None

    def render_board(
        self
    ) -> None:
        
        self.board_column.controls.clear()
        self.board_column.spacing = self.scaled(-6)
        state = self.env.get_state()

        for row_index, row in enumerate(state):
            cells = [
                self.create_cell(row_index, col_index, value)
                for col_index, value in enumerate(row)
            ]
            self.board_column.controls.append(
                ft.Container(
                    content=ft.Row(controls=cells, spacing=self.cell_gap()),
                    margin=self._left_margin(row_index * self.row_offset()),
                )
            )

    def create_board_stack(
        self
    ) -> ft.Stack:
    
        width = self.board_width()
        height = self.board_height()
        self.board_column.left = self.board_inset_x()
        self.board_column.top = self.board_inset_y()

        return ft.Stack(
            width=width,
            height=height,
            controls=[
                self.create_edge_canvas(width, height),
                self.board_column,
            ],
        )

    def create_edge_canvas(
        self,
        width: int | float,
        height: int | float
    ) -> cv.Canvas:
    
        return cv.Canvas(
            width=width,
            height=height,
            shapes=[
                self.create_edge_path(
                    self.top_edge_points(),
                    _FletSymbols.colors.BLUE_500,
                ),
                self.create_edge_path(
                    self.bottom_edge_points(),
                    _FletSymbols.colors.BLUE_500,
                ),
                self.create_edge_path(
                    self.left_edge_points(),
                    _FletSymbols.colors.RED_500,
                ),
                self.create_edge_path(
                    self.right_edge_points(),
                    _FletSymbols.colors.RED_500,
                ),
            ],
        )

    def create_edge_path(
        self,
        points: list[tuple[float, float]],
        color: str,
    ) -> cv.Path:

        elements = [cv.Path.MoveTo(*points[0])]
        elements.extend(cv.Path.LineTo(*point) for point in points[1:])

        return cv.Path(
            elements,
            paint=ft.Paint(
                color=color,
                stroke_cap=ft.StrokeCap.ROUND,
                stroke_join=ft.StrokeJoin.ROUND,
                stroke_width=self.edge_stroke_width(),
                style=ft.PaintingStyle.STROKE,
            ),
        )

    def cell_vertices(
        self,
        row: int,
        col: int
    ) -> list[tuple[float, float]]:
    
        cell_size = self.cell_size()
        hex_radius = self.hex_radius()
        center_x = (
            self.board_inset_x()
            + row * self.row_offset()
            + col * (cell_size + self.cell_gap())
            + cell_size / 2
        )
        center_y = self.board_inset_y() + row * self.row_pitch() + cell_size / 2
        half_height = sqrt(3) * hex_radius / 2

        return [
            (center_x - hex_radius / 2, center_y - half_height),
            (center_x + hex_radius / 2, center_y - half_height),
            (center_x + hex_radius, center_y),
            (center_x + hex_radius / 2, center_y + half_height),
            (center_x - hex_radius / 2, center_y + half_height),
            (center_x - hex_radius, center_y),
        ]

    def top_edge_points(
        self
    ) -> list[tuple[float, float]]:
    
        return self.edge_points(
            ((0, col) for col in range(self.env.size)),
            (5, 0, 1, 2),
        )

    def bottom_edge_points(
        self
    ) -> list[tuple[float, float]]:
    
        row = self.env.size - 1
    
        return self.edge_points(
            ((row, col) for col in range(self.env.size)),
            (5, 4, 3, 2),
        )

    def left_edge_points(
        self
    ) -> list[tuple[float, float]]:
        
        return self.edge_points(
            ((row, 0) for row in range(self.env.size)),
            (0, 5, 4),
        )

    def right_edge_points(
        self
    ) -> list[tuple[float, float]]:
        col = self.env.size - 1
        
        return self.edge_points(
            ((row, col) for row in range(self.env.size)),
            (1, 2, 3),
        )

    def edge_points(
        self,
        cells,
        vertex_indexes: tuple[int, ...],
    ) -> list[tuple[float, float]]:
        
        points: list[tuple[float, float]] = []
        for row, col in cells:
            vertices = self.cell_vertices(row, col)
            points.extend(vertices[index] for index in vertex_indexes)
        
        return points

    def board_width(
        self
    ) -> float:
    
        return (
            2 * self.board_inset_x()
            + (self.env.size - 1) * self.row_offset()
            + self.env.size * self.cell_size()
            + (self.env.size - 1) * self.cell_gap()
        )

    def board_height(
        self
    ) -> float:
    
        return (
            2 * self.board_inset_y()
            + (self.env.size - 1) * self.row_pitch()
            + self.cell_size()
        )

    def create_cell(
        self, 
        row: int, 
        col: int, 
        value: int
    ) -> ft.Control:

        color = self.cell_color(value)
        disabled = (
            value != HexEnv.EMPTY
            or self.env.winner is not None
            or self.player_modes[self.env.current_player] != _PlayerModes.human
        )

        return ft.GestureDetector(
            on_tap=(
                None
                if disabled
                else lambda _event, r=row, c=col: self.handle_cell_click(r, c)
            ),
            mouse_cursor=ft.MouseCursor.FORBIDDEN if disabled else ft.MouseCursor.CLICK,
            content=ft.Container(
                width=self.cell_size(),
                height=self.cell_size(),
                alignment=_FletSymbols.center,
                content=ft.Text(
                    "⬢",
                    size=self.scaled(46),
                    color=color,
                    weight=ft.FontWeight.BOLD,
                ),
                tooltip=f"Row {row + 1}, column {col + 1}",
            ),
        )

    def cell_color(
        self,
        value: int
    ) -> str:
    
        if value == HexEnv.RED:
            return _FletSymbols.colors.RED_500
        if value == HexEnv.BLUE:
            return _FletSymbols.colors.BLUE_500
    
        return _FletSymbols.colors.GREY_300

    def update_status(
        self
    ) -> None:
    
        winner = self.env.winner
        board_is_full = not self.env.get_legal_moves()
        segments, fallback, color = self.status_message(winner, board_is_full)
        self._set_text(segments, fallback, color)

        self.schedule_auto_reset_if_needed(winner is not None or board_is_full)

    def status_message(
        self,
        winner: int | None,
        board_is_full: bool,
    ) -> tuple[list[tuple[str, str | None]] | None, str, str]:
    
        if winner == HexEnv.RED:
            return (
                [
                    ("赤", _FletSymbols.colors.RED_500),
                    ("の勝ち！ 左から右につながりました。", None),
                ],
                "赤の勝ち！ 左から右につながりました。",
                _FletSymbols.colors.GREY_900,
            )
        
        if winner == HexEnv.BLUE:
            return (
                [
                    ("青", _FletSymbols.colors.BLUE_500),
                    ("の勝ち！ 上から下につながりました。", None),
                ],
                "青の勝ち！ 上から下につながりました。",
                _FletSymbols.colors.GREY_900,
            )
        
        if board_is_full:
            return None, "ゲームオーバー。", _FletSymbols.colors.GREY_800
        
        return self.turn_status_message()

    def turn_status_message(
        self
    ) -> tuple[list[tuple[str, str | None]], str, str]:
    
        player = self.env.current_player
        color_name = "赤" if player == HexEnv.RED else "青"
        goal = "左から右" if player == HexEnv.RED else "上から下"
        player_mode = self.player_modes[player]

        if player_mode == _PlayerModes.human:
            return (
                [
                    ("あなたの番：", None),
                    (color_name, self._player_color(player)),
                    (f"は{goal}につなげます。", None),
                ],
                f"あなたの番：{color_name}は{goal}につなげます。",
                _FletSymbols.colors.GREY_900,
            )

        mode = _PlayerModes.labels[player_mode]
        
        return (
            [
                (color_name, self._player_color(player)),
                (f"（{mode}）の番です。", None),
            ],
            f"{color_name}（{mode}）の番です。",
            _FletSymbols.colors.GREY_900,
        )


class _FletLauncher:
    
    def __init__(
        self,
        rl_agent: DeepQNetwork | None,
        heuristic_config: HeuristicConfig | None,
    ) -> None:
        self.rl_agent: DeepQNetwork | None = rl_agent
        self.heuristic_config: HeuristicConfig | None = heuristic_config

    def mount_page(self, page: ft.Page) -> None:
        view = HexGameView(page, self.rl_agent, self.heuristic_config)
        page.views.clear()
        page.views.append(view.build())
        page.update()

    def run(
        self
    ) -> None:
    
        if self._is_wsl():
            # Flet desktop windows cannot open directly from WSL.
            print("WSL detected; skipping Flet desktop mode.")
            self._run_browser(open_from_wsl=True)
            return

        try:
            ft.app(target=self.mount_page)
        except KeyboardInterrupt:
            raise
        except SystemExit as error:
            if error.code in (0, None):
                raise
            print(f"Desktop launch failed with exit code {error.code}.")
            self._run_browser()
        except Exception as error:
            print(f"Desktop launch failed: {error}")
            self._run_browser()

    def _run_browser(
        self,
        open_from_wsl: bool = False
    ) -> None:
    
        if not open_from_wsl:
            print("Opening Hex in browser mode.")
            ft.app(target=self.mount_page, view=ft.AppView.WEB_BROWSER)
            return

        port = self._find_free_port()
        url = f"http://127.0.0.1:{port}"
        os.environ["FLET_DISPLAY_URL_PREFIX"] = "Hex URL:"
        threading.Thread(
            target=self._open_wsl_browser,
            args=(url,),
            daemon=True,
        ).start()
        print(f"Opening Hex in browser mode: {url}")
        ft.app(
            target=self.mount_page,
            view=ft.AppView.WEB_BROWSER,
            port=port,
        )

    def _is_wsl(
        self
    ) -> bool:
    
        if "WSL_DISTRO_NAME" in os.environ or "WSL_INTEROP" in os.environ:
            return True

        try:
            with open("/proc/sys/kernel/osrelease", encoding="utf-8") as file:
                return "microsoft" in file.read().lower()
        except OSError:
            return False

    def _find_free_port(
        self
    ) -> int:
        
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            return sock.getsockname()[1]

    def _open_wsl_browser(
        self,
        url: str
    ) -> None:
    
        # Flet starts the server inside ft.app(); opening immediately races it.
        time.sleep(_Layout.wsl_browser_delay_seconds)
        try:
            subprocess.Popen(
                ["cmd.exe", "/c", "start", "", url],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError:
            print(f"Open this URL in your browser: {url}")


def run(
    rl_agent: DeepQNetwork | None = None,
    heuristic_config: HeuristicConfig | None = None,
) -> None:

    _FletLauncher(rl_agent, heuristic_config).run()
