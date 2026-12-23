#!/usr/bin/env python

# Copyright (c) 2019 Intel Labs
#
# This work is licensed under the terms of the MIT license.
# For a copy, see <https://opensource.org/licenses/MIT>.

# Allows controlling a vehicle with a keyboard. For a simpler and more
# documented example, please take a look at tutorial.py.

"""
Welcome to CARLA manual control with steering wheel Logitech G29.

To drive start by preshing the brake pedal.
Change your wheel_config.ini according to your steering wheel.

To find out the values of your steering wheel use jstest-gtk in Ubuntu.

"""

from __future__ import print_function


# ==============================================================================
# -- find carla module ---------------------------------------------------------
# ==============================================================================


import glob
import os
import sys
import time

try:
    sys.path.append(glob.glob('../carla/dist/carla-*%d.%d-%s.egg' % (
        sys.version_info.major,
        sys.version_info.minor,
        'win-amd64' if os.name == 'nt' else 'linux-x86_64'))[0])

    # agents 폴더 경로를 PYTHONPATH에 추가
    current_dir = os.path.dirname(os.path.abspath(__file__))
    carla_path = os.path.join(os.path.dirname(current_dir), 'carla')

    # CARLA agents 경로 찾기 (Sub3 방식 - 더 많은 경로 시도)
    possible_paths = [
        carla_path,  # 현재 디렉토리 기준
        os.path.join(os.path.expanduser('~'), 'CARLA_0.9.14', 'PythonAPI', 'carla'),
    ]

    agents_found = False
    for path in possible_paths:
        agents_check = os.path.join(path, 'agents')
        if os.path.exists(agents_check):
            sys.path.insert(0, path)
            print(f"agents 경로 찾음: {agents_check}")
            agents_found = True
            break

    if not agents_found:
        print("WARNING: agents 폴더를 찾을 수 없습니다.")
        print("다음 경로들을 확인했습니다:")
        for path in possible_paths:
            print(f"  - {os.path.join(path, 'agents')}")

except IndexError:
    pass


# ==============================================================================
# -- imports -------------------------------------------------------------------
# ==============================================================================


import carla

from carla import ColorConverter as cc

import argparse
import collections
import datetime
import logging
import math
import random
import re
import weakref
from collections import deque

if sys.version_info >= (3, 0):

    from configparser import ConfigParser

else:

    from ConfigParser import RawConfigParser as ConfigParser

try:
    import pygame
    from pygame.locals import KMOD_CTRL
    from pygame.locals import KMOD_SHIFT
    from pygame.locals import K_0
    from pygame.locals import K_9
    from pygame.locals import K_BACKQUOTE
    from pygame.locals import K_BACKSPACE
    from pygame.locals import K_COMMA
    from pygame.locals import K_DOWN
    from pygame.locals import K_ESCAPE
    from pygame.locals import K_F1
    from pygame.locals import K_LEFT
    from pygame.locals import K_PERIOD
    from pygame.locals import K_RIGHT
    from pygame.locals import K_SLASH
    from pygame.locals import K_SPACE
    from pygame.locals import K_TAB
    from pygame.locals import K_UP
    from pygame.locals import K_a
    from pygame.locals import K_c
    from pygame.locals import K_d
    from pygame.locals import K_h
    from pygame.locals import K_j
    from pygame.locals import K_l
    from pygame.locals import K_m
    from pygame.locals import K_o
    from pygame.locals import K_p
    from pygame.locals import K_q
    from pygame.locals import K_r
    from pygame.locals import K_s
    from pygame.locals import K_w
    from pygame.locals import K_RETURN
    from pygame.locals import K_2
    from agents.navigation.global_route_planner import GlobalRoutePlanner
    print("GlobalRoutePlanner가 성공적으로 import되었습니다.")
except ImportError as exc:
    raise RuntimeError(
        "Install pygame and add CARLA PythonAPI/carla to PYTHONPATH for agents.navigation."
    ) from exc

try:
    import numpy as np
except ImportError:
    raise RuntimeError('cannot import numpy, make sure numpy package is installed')


# ==============================================================================
# -- Global functions ----------------------------------------------------------
# ==============================================================================


def find_weather_presets():
    rgx = re.compile('.+?(?:(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])|$)')
    name = lambda x: ' '.join(m.group(0) for m in rgx.finditer(x))
    presets = [x for x in dir(carla.WeatherParameters) if re.match('[A-Z].+', x)]
    return [(getattr(carla.WeatherParameters, x), name(x)) for x in presets]


def get_actor_display_name(actor, truncate=250):
    name = ' '.join(actor.type_id.replace('_', '.').title().split('.')[1:])
    return (name[:truncate - 1] + u'\u2026') if len(name) > truncate else name


def _nearest_tl_stop_ahead(ego_loc, ego_fwd, wp, max_dist=120.0, lateral_tol=4.0):
    """
    return: (best_dist, best_sw_loc, best_light) or (nan, None, None)
    """
    try:
        tls = wp.get_world().get_actors().filter('traffic.traffic_light')
    except Exception:
        return float('nan'), None, None

    # 전방 단위 벡터 (2D)
    f2 = math.hypot(ego_fwd.x, ego_fwd.y) or 1.0
    fx, fy = ego_fwd.x / f2, ego_fwd.y / f2

    best_d = float('inf')
    best_sw_loc = None
    best_light = None

    for tl in tls:
        try:
            for sw in tl.get_stop_waypoints():
                sw_loc = sw.transform.location
                relx = sw_loc.x - ego_loc.x
                rely = sw_loc.y - ego_loc.y
                # (1) 전방 필터
                if (fx * relx + fy * rely) <= 0:
                    continue
                # (2) 횡오프셋 제한
                lateral = abs(fx * rely - fy * relx)
                if lateral > lateral_tol:
                    continue
                # (3) 거리 제한
                d = math.hypot(relx, rely)
                if d <= max_dist and d < best_d:
                    # 같은 도로 우선(약한 가중치)
                    if wp and sw.road_id != wp.road_id:
                        d *= 1.05
                    best_d = d
                    best_sw_loc = sw_loc
                    best_light = tl
        except Exception:
            continue

    if best_sw_loc is None:
        return float('nan'), None, None
    return best_d, best_sw_loc, best_light


# ==============================================================================
# -- World ---------------------------------------------------------------------
# ==============================================================================


class World(object):
    def __init__(self, carla_world, hud, args):
        self.world = carla_world
        self.hud = hud
        self.player = None
        self.collision_sensor = None
        self.lane_invasion_sensor = None
        self.gnss_sensor = None
        self.camera_manager = None
        self._weather_presets = find_weather_presets()
        self._weather_index = 0
        self._actor_filter = args.filter
        self.quality = args.quality

        # 내비게이션 관련 변수 추가
        self.route_planner = None
        self.route = []
        self.current_route_index = 0
        self.destination_set = False
        self.nav_direction = "Continue"

        # 내비게이션 HUD 표시용 변수
        self.nav_distance = 0.0
        self.nav_waypoint_info = "0/0"

        # === 내비 안내용 상태 ===
        self.nav_next_text = "Continue"
        self.nav_next_distance = 0.0
        self.nav_far_threshold_m = 260   # 먼 예고(고속도로용): 더 일찍 텍스트 등장
        self.nav_near_threshold_m = 90   # 근거리 기준: now로 바꾸는 임계거리

        # === 시나리오 시작/종료 상태 플래그 ===
        self.await_start = True
        self.scenario_started = False
        self.await_exit = False
        self._scenario_start_time = None
        self.request_quit = False

        # === 조작 연습 모드 (Sub3 방식) ===
        self.practice_mode = True              # 연습 모드 활성화
        self.practice_step = 0                 # 현재 연습 단계 (0~4)
        self.practice_steps = [
            "Wiper",           # 0: 와이퍼
            "Left Blinker",    # 1: 좌측 깜빡이
            "Right Blinker",   # 2: 우측 깜빡이
            "Accelerator",     # 3: 가속 페달
            "Brake"            # 4: 브레이크
        ]
        self._practice_wiper_done = False
        self._practice_left_blinker_done = False
        self._practice_right_blinker_done = False
        self._practice_accel_done = False
        self._practice_brake_done = False

        # === 목적지 도달 및 시나리오 종료 ===
        self.final_arrival_threshold_m = 15.0   # 목적지 도달 판정 거리 (더 넓게 설정)
        self._arrived_flag = False

        # === 카운트다운 시스템 ===
        self._start_count = 3
        self._start_next_wall = None

        # --- Navigation configuration ---
        # 경유지 사용(필수 경유 좌표 통과)
        self.use_destination_only = False
        # Set your final destination here (최종 목적지: 10번째 waypoint - 새 위치!)
        self.destination_location = carla.Location(x=255.5, y=-261.0, z=0.5)

        # 멀티-스톱 경로용 변수 (Sub3 방식)
        self._stops_queue = []          # [via1, via2, ..., final]
        self._stop_end_indices = []     # 각 스톱(구간) 끝나는 self.route 인덱스
        self._current_stop_idx = 0      # 현재 '다음 경유지'의 인덱스
        self._final_destination = None  # 마지막 스톱(최종 목적지)
        self.via_arrival_threshold_m = 12.0  # 경유지 도달 판정(거리)

        # 단순한 웨이포인트 시스템 (호환성)
        self.waypoints = []
        self.current_waypoint_index = 0
        self.spawn_location = None

        # Indicator status
        self.indicator_status = "OFF"

        # === Sub4 방식: 위치 기반 비 트리거 (50m 이내 접근 시) ===
        self.rain_started = False
        self.rain_stopped = False
        self.rain_trigger_location = carla.Location(x=14.7, y=-193.2, z=0.0)  # 7번째 waypoint 근처에서 비 시작
        self.rain_trigger_radius = 50.0  # 50m 이내 접근 시 트리거
        # 비 그침은 8번째 waypoint 위치로 설정
        self.rain_stop_location = carla.Location(x=202.4, y=-323.4, z=0.0)  # 8번째 waypoint에서 비 그침
        self.rain_stop_radius = 50.0  # 50m 이내 접근 시 트리거

        # ★ 시나리오-공통: 신호등 주기 강제 단축(1회만 수행)
        self._traffic_tuned = False

        # === 테슬라 차량 단순 생성 ===
        self.tesla = None
        self.tesla_stage = 0  # 0: 직진 중, 1: 정지 상태, 2: 자동 주행 재개
        self.tesla_start_location = carla.Location(x=349.0, y=-193.2, z=0.5)
        self.tesla_target_location = carla.Location(x=349.0, y=-143.2, z=0.5)  # 50m 직진

        # === 신호등 강제 제어 시나리오 ===
        self._traffic_light_triggered = False
        self._traffic_light_red_start_time = None
        self._target_traffic_light_location = carla.Location(x=299.6, y=-246.7, z=0.5)  # 이미지 좌표
        self._controlled_traffic_lights = []  # 제어할 모든 신호등들

        self.apply_quality_settings()
        self.restart()
        self.world.on_tick(hud.on_world_tick)

        # 연습 모드 중에는 HUD 시간 정지
        self.hud._freeze_time = True  # 연습 모드 시작 시 시간 정지

    def apply_quality_settings(self):
        """Apply graphics quality settings for better performance"""
        settings = self.world.get_settings()

        if self.quality == 'low':
            # Low quality settings for maximum performance
            settings.no_rendering_mode = False  # Keep rendering but optimize
            settings.synchronous_mode = False   # Async mode for better performance
            settings.fixed_delta_seconds = None

            # Apply low quality graphics settings
            try:
                # Disable expensive rendering features
                settings.disable_all_rendering = False
                settings.disable_rendering = False

                # Reduce rendering distance and quality
                settings.max_render_distance = 20.0  # Very short distance for max performance

                # Disable some expensive features
                try:
                    # Reduce traffic density
                    traffic_manager = self.world.get_trafficmanager()
                    traffic_manager.set_global_distance_to_leading_vehicle(2.0)
                    traffic_manager.set_hybrid_physics_mode(True)
                    traffic_manager.set_hybrid_physics_radius(70.0)
                except:
                    pass

            except Exception as e:
                print(f"Quality settings error: {e}")

        elif self.quality == 'medium':
            # Medium quality settings
            settings.max_render_distance = 200.0
            settings.disable_all_rendering = False
            settings.disable_rendering = False

        else:  # high
            # High quality settings
            settings.max_render_distance = 1000.0
            settings.disable_all_rendering = False
            settings.disable_rendering = False

        self.world.apply_settings(settings)
        print(f"Applied {self.quality} quality settings")

    def restart(self):
        # Keep same camera config if the camera manager exists.
        cam_index = self.camera_manager.index if self.camera_manager is not None else 0
        cam_pos_index = self.camera_manager.transform_index if self.camera_manager is not None else 0
        # Get a random blueprint.
        blueprint = self.world.get_blueprint_library().find("vehicle.audi.tt")
        blueprint.set_attribute('role_name', 'hero')
        if blueprint.has_attribute('color'):
            color = random.choice(blueprint.get_attribute('color').recommended_values)
            blueprint.set_attribute('color', color)
        # Spawn the player.
        if self.player is not None:
            self.destroy()
        # 🚗 고정 위치에 스폰
        fixed_spawn = carla.Transform(
            carla.Location(x=279.7, y=-220.1, z=1.5),
            #carla.Rotation(yaw=90.0)
        )
        self.player = self.world.try_spawn_actor(blueprint, fixed_spawn)


        if self.player is None:
            print("⚠️ 고정 좌표에 스폰 실패 → 랜덤 위치로 시도")
            spawn_points = self.world.get_map().get_spawn_points()
            for sp in spawn_points:
                self.player = self.world.try_spawn_actor(blueprint, sp)
                if self.player is not None:
                    break

        if self.player is None:
            raise RuntimeError("🚫 모든 위치에서 차량 스폰 실패")

        # 🚗 플레이어 스폰 직후, 센서 생성 이전
        from collections import deque
        self._lane_inv_queue = deque()
        # 월드 객체에 큐를 여러 방법으로 연결
        setattr(self.world, "_lane_inv_queue", self._lane_inv_queue)  # 센서 콜백에서 world 통해 접근
        self.world._lane_inv_queue = self._lane_inv_queue  # 직접 속성으로도 설정
        self._last_lane_log_ts = -1.0

        # (Optional) lighten coasting feel a bit (Sub3와 동일)
        try:
            phys = self.player.get_physics_control()
            phys.drag_coefficient = max(0.05, phys.drag_coefficient * 0.55)
            self.player.apply_physics_control(phys)
            print(f"[PHYS] Drag coefficient tuned for smoother coasting: {phys.drag_coefficient:.3f}")
        except Exception:
            pass
        # ▶ 스폰 직후 Drive(1단)로 세팅해 '기어>=1' 조건을 즉시 만족
        try:
            self.player.apply_control(carla.VehicleControl(
                throttle=0.0, brake=0.0, hand_brake=False, gear=1
            ))
            print("[INIT] Set initial gear=1 (Drive) for creep.")
        except Exception:
            pass

        # 글로벌 월드 객체에도 큐 연결 (센서 콜백에서 접근 가능하도록)
        try:
            import sys
            main_module = sys.modules.get('__main__')
            if main_module:
                main_module.world = self.world
        except Exception as e:
            pass

        # Set up the sensors.
        self.collision_sensor = CollisionSensor(self.player, self.hud)
        self.lane_invasion_sensor = LaneInvasionSensor(self.player, self.hud)
        self.gnss_sensor = GnssSensor(self.player)
        self.camera_manager = CameraManager(self.player, self.hud)
        self.camera_manager.transform_index = cam_pos_index
        self.camera_manager.set_sensor(cam_index, notify=False)
        actor_type = get_actor_display_name(self.player)
        self.hud.notification(actor_type)

        self.spawn_location = self.player.get_location()

        # ▶ 제동 토크 상향: 기본 대비 ~1.6배 (필요시 더 올려도 됨)
        try:
            phys = self.player.get_physics_control()
            for w in phys.wheels:
                w.max_brake_torque = w.max_brake_torque * 1.6
                w.max_handbrake_torque = w.max_handbrake_torque * 1.2
            self.player.apply_physics_control(phys)
            print(f"[BrakeTune] max_brake_torque boosted.")
        except Exception as e:
            print(f"[BrakeTune] physics control failed: {e}")

        # ────────────────────────────────────────────
        # ✅ 새로운 11개 waypoint 구성 (스폰 위치 추가!)
        # ────────────────────────────────────────────
        self.waypoints = [
            self.spawn_location,                        # 0: 스폰 위치 (초반 길안내 정확도↑)
            carla.Location(x=285.8, y=-235.4, z=0.5),   # 1: 시작 지점
            carla.Location(x=299.6, y=-246.7, z=0.5),   # 2: 신호등 위치
            carla.Location(x=298.8, y=-245.7, z=0.5),   # 3: 교차로
            carla.Location(x=349.0, y=-193.2, z=0.5),   # 4: 테슬라 위치
            carla.Location(x=282.0, y=-172.7, z=0.5),   # 5: 이미지1 좌표
            carla.Location(x=224.1, y=-173.0, z=0.5),   # 6: 이미지2 좌표
            carla.Location(x=75.7, y=-173.6, z=0.5),    # 7: 이미지3,4 좌표 (비 시작!)
            carla.Location(x=202.4, y=-323.4, z=0.5),   # 8: 비 그침 지점
            carla.Location(x=213.5, y=-306.4, z=0.5),   # 9: 좌회전 지점
            carla.Location(x=255.5, y=-261.0, z=0.5),   # 10: 최종 목적지 (우회전 후 종료!)
        ]
        self.current_waypoint_index = 1        # 다음 타겟=1번째 waypoint
        self.use_destination_only = False

        # 내비게이션 구축
        self.setup_navigation()

        # 테슬라 차량 스폰은 tick에서 처리 (플레이어 준비 후)

        # ────────────────────────────────────────────
        # ✅ CSV 로깅 시스템은 시나리오 시작 시 초기화됨
        # ────────────────────────────────────────────
        self.log_enabled = False



        # ────────────────────────────────────────────
        # (1) 고정된 신호등 시간으로 재설정
        #     └─ world.reload_world() 후에도 다시 호출되도록 flag 사용
        # ────────────────────────────────────────────
        if not self._traffic_tuned:
            self.adjust_traffic_lights(green=10.0, yellow=2.0, red=2.0)  # 초록불 비중 증가, 대기시간 단축
            self._traffic_tuned = True

        # 신호등 주기 지속 적용을 위한 카운터 초기화
        self._light_cycle_apply_counter = 0

        # ────────────────────────────────────────────
        # (2) Traffic Manager 설정
        #     └─ AI 차량들의 자연스러운 움직임을 위한 설정
        # ────────────────────────────────────────────
        try:
            self.tm_port = 8000
            # World 객체에는 get_client()가 없으므로 새로 생성
            client = carla.Client('127.0.0.1', 2000)
            client.set_timeout(10.0)
            self.tm = client.get_trafficmanager(self.tm_port)
            tm = self.tm  # 로컬 변수로도 보관

            self.tm.set_global_distance_to_leading_vehicle(8.0)
            self.tm.set_random_device_seed(42)
            # 0.9.14엔 전역 speed diff API가 없을 수 있으므로 가드
            if hasattr(self.tm, 'set_global_percentage_speed_difference'):
                self.tm.set_global_percentage_speed_difference(0.0)
            self.tm.set_respawn_dormant_vehicles(False)  # 테스트/재현 안정성 ↑ (원하면 True)
            self.tm.set_synchronous_mode(False)

            print("🚦 Traffic Manager 설정 완료")
        except Exception as e:
            print(f"Traffic Manager 설정 실패: {e}")

        # 혼잡 구간 차량 ID 추적용 세트 초기화
        self.jam_vehicles = set()

        # --- 기본 설정 ---
        self._baseline_speed_p = {}        # 차량별 평시 속도 퍼센트 캐시
        self._last_limit_kmh = {}    # v.id -> 마지막으로 본 제한속도

        # ────────────────────────────────────────────
        # ✅ 시작 시 맑은 날씨 설정
        # ────────────────────────────────────────────
        try:
            # 맑은 날씨로 설정
            weather = carla.WeatherParameters(
                precipitation=0.0,  # 비 없음
                precipitation_deposits=0.0,  # 도로 건조
                wind_intensity=0.0,  # 바람 없음
                sun_altitude_angle=70.0,  # 맑은 하늘
                fog_density=0.0  # 안개 없음
            )
            self.world.set_weather(weather)
            print("☀️ 시작 시 맑은 날씨 설정 완료")
        except Exception as e:
            print(f"날씨 설정 실패: {e}")

        # 🚀 성능 최적화: AI 차량 수 감소 (5대 → 2대)
        self.fixed_spawn_points = [
            carla.Location(x=400.0, y=50.0, z=0.5),     # 테슬라 구역에서 멀리
            carla.Location(x=380.0, y=80.0, z=0.5),     # 테슬라 구역에서 멀리
        ]

        # ────────────────────────────────────────────
        # (3) 신호등 앞 핵심 정체 차량 스폰
        # └─ 병목존이 필요 없으므로 제거
        # ────────────────────────────────────────────
        # self.ensure_jam_origin()
        # # TM이 초기화된 후에만 스폰
        # if hasattr(self, 'tm'):
        #     self.spawn_jam_core(jam_size=10, spacing=7.0)   # 핵심 10대

    # ------------------------------------------------
    # util: 신호등 주기 조절
    # ------------------------------------------------
    def adjust_traffic_lights(self, green=8.0, yellow=3.0, red=8.0):
        for tl in self.world.get_actors().filter('traffic.traffic_light*'):
            try:
                tl.set_green_time(green)
                tl.set_yellow_time(yellow)
                tl.set_red_time(red)
            except RuntimeError:
                pass
        print(f"🚦 신호등 주기 설정: 녹색={green}s, 노란색={yellow}s, 빨간색={red}s")

    def show_start_instructions(self):
        """시작 안내 메시지 표시"""
        try:
            # Sub2와 동일한 카운트다운 시작
            self._start_count = 3
            self._start_next_wall = time.time() + 1.0
            self.hud.show_center_overlay("Scenario will start in 3", dim_alpha=180)

            print("📋 시작 카운트다운 표시 완료")

        except Exception as e:
            print(f"시작 안내 메시지 표시 실패: {e}")

    # === 조작 연습 모드 관련 메서드 (Sub3 방식) ===
    def show_practice_instruction(self):
        """현재 연습 단계의 안내 메시지 표시"""
        if not self.practice_mode or self.practice_step >= len(self.practice_steps):
            return

        step_name = self.practice_steps[self.practice_step]
        remaining = len(self.practice_steps) - self.practice_step

        # 단계별 안내 메시지
        instructions = {
            "Wiper": "Press L3 (or M key) to toggle Wiper",
            "Left Blinker": "Press Button 5 (or J key) for Left Blinker",
            "Right Blinker": "Press Button 4 (or L key) for Right Blinker",
            "Accelerator": "Press Accelerator pedal (or W key)",
            "Brake": "Press Brake pedal (or S key)"
        }

        instruction = instructions.get(step_name, "")
        message = f"Practice Controls\n({remaining}/{len(self.practice_steps)})\n\n{instruction}\n\n(Press R3 to skip)"
        self.hud.show_center_overlay(message, dim_alpha=180)

    def check_practice_input(self):
        """연습 입력 감지 및 다음 단계로 진행"""
        if not self.practice_mode or self.practice_step >= len(self.practice_steps):
            return

        step_name = self.practice_steps[self.practice_step]
        completed = False

        # 각 단계별 완료 확인 (한 번만 처리되도록)
        if step_name == "Wiper" and self._practice_wiper_done:
            completed = True
            self._practice_wiper_done = False  # 즉시 리셋
            self.hud.notification("✅ Wiper: OK", seconds=1.5)
        elif step_name == "Left Blinker" and self._practice_left_blinker_done:
            completed = True
            self._practice_left_blinker_done = False  # 즉시 리셋
            self.hud.notification("✅ Left Blinker: OK", seconds=1.5)
        elif step_name == "Right Blinker" and self._practice_right_blinker_done:
            completed = True
            self._practice_right_blinker_done = False  # 즉시 리셋
            self.hud.notification("✅ Right Blinker: OK", seconds=1.5)
        elif step_name == "Accelerator" and self._practice_accel_done:
            completed = True
            self._practice_accel_done = False  # 즉시 리셋
            self.hud.notification("✅ Accelerator: OK", seconds=1.5)
        elif step_name == "Brake" and self._practice_brake_done:
            completed = True
            self._practice_brake_done = False  # 즉시 리셋
            self.hud.notification("✅ Brake: OK", seconds=1.5)

        if completed:
            self.practice_step += 1
            time.sleep(0.3)  # 짧은 딜레이

            if self.practice_step >= len(self.practice_steps):
                # 모든 연습 완료 → 대기 상태로 전환 (동그라미 버튼 눌러야 시작)
                self.practice_mode = False
                self.await_start = True  # 시작 대기 상태 유지
                self.hud.notification("🎉 Practice Complete!", seconds=2.0)
                time.sleep(0.5)
                # 카운트다운 시작 (3...2...1...)
                self._start_count = 3
                self._start_next_wall = time.time() + 1.0
                self.hud.show_center_overlay("Scenario will start.\n3", dim_alpha=180)
                print("🎉 연습 완료! 카운트다운 시작...")
            else:
                # 다음 단계 안내 표시
                self.show_practice_instruction()

    def start_scenario(self):
        """시나리오 시작"""
        try:
            self.scenario_started = True
            self.await_start = False
            self._scenario_start_time = time.time()

            # === 시간 정지 해제 ===
            self.hud._freeze_time = False
            print("⏯️ 시뮬레이션 시간 재개")

            # === 연습 모드에서 사용한 와이퍼/깜빡이 초기화 ===
            try:
                # 와이퍼 끄기
                if hasattr(self, 'controller') and self.controller:
                    self.controller._wiper_level = 0
                    print("💧 와이퍼 초기화: OFF")

                # 모든 깜빡이 끄기
                self.player.set_light_state(carla.VehicleLightState.NONE)
                self.indicator_status = "OFF"
                print("🚦 깜빡이 초기화: OFF")
            except Exception as e:
                print(f"초기화 실패: {e}")

            # CSV 로깅 시스템 시작
            self.init_csv_logging()

            # 오버레이 닫기
            self.hud.hide_center_overlay()

            self.hud.notification("🚗 Scenario started! Drive safely!", seconds=3.0)
            print("🚗 시나리오가 시작되었습니다!")

        except Exception as e:
            print(f"시나리오 시작 실패: {e}")

    def spawn_tesla_simple(self):
        """테슬라 차량을 단순하게 생성하고 직진만 하도록 설정"""
        try:
            print("[TESLA] 블루프린트 검색 시작...")

            # 테슬라 블루프린트 찾기
            tesla_bp = self.world.get_blueprint_library().find('vehicle.tesla.model3')
            print(f"[TESLA] Model3 블루프린트: {'✅ 찾음' if tesla_bp else '❌ 없음'}")

            if not tesla_bp:
                tesla_bp = self.world.get_blueprint_library().find('vehicle.tesla.cybertruck')
                print(f"[TESLA] Cybertruck 블루프린트: {'✅ 찾음' if tesla_bp else '❌ 없음'}")

            if not tesla_bp:
                # 백업 블루프린트들도 시도
                backup_blueprints = ['vehicle.audi.a2', 'vehicle.audi.tt', 'vehicle.bmw.grandtourer']
                for bp_name in backup_blueprints:
                    tesla_bp = self.world.get_blueprint_library().find(bp_name)
                    if tesla_bp:
                        print(f"[TESLA] 백업 블루프린트 사용: {bp_name}")
                        break

            if not tesla_bp:
                print("❌ 사용 가능한 차량 블루프린트가 없습니다!")
                return

            # 흰색으로 설정
            if tesla_bp.has_attribute('color'):
                tesla_bp.set_attribute('color', '255,255,255')
                print("[TESLA] 흰색으로 설정 완료")

            # 시작 위치
            start_location = self.tesla_start_location
            tesla_transform = carla.Transform(start_location, carla.Rotation(yaw=90))
            print(f"[TESLA] 스폰 위치: {start_location}")

            tesla = self.world.try_spawn_actor(tesla_bp, tesla_transform)

            if tesla:
                self.tesla = tesla
                self.tesla.set_simulate_physics(True)
                self.tesla.set_autopilot(False)
                # ai_vehicles 속성이 없으면 생성
                if not hasattr(self, 'ai_vehicles'):
                    self.ai_vehicles = []
                self.ai_vehicles.append(tesla)
                print("[TESLA] 차량 설정 완료")

                self.tesla_stage = 0  # 직진 중
                print(f"[TESLA] ✅ 최종 스폰 성공! 시작: {start_location}")
                print(f"[TESLA] 🎯 목표: 50m 직진 to {self.tesla_target_location}")
            else:
                print("❌ 테슬라 차량 스폰 실패! 위치에 문제가 있을 수 있습니다.")
                # 다른 위치들도 시도해보자
                alternative_locations = [
                    carla.Location(x=349.0, y=-193.2, z=1.0),  # z 높이 조정
                    carla.Location(x=350.0, y=-193.2, z=0.5),  # x 약간 이동
                    carla.Location(x=349.0, y=-192.2, z=0.5),  # y 약간 이동
                ]

                for alt_loc in alternative_locations:
                    alt_transform = carla.Transform(alt_loc, carla.Rotation(yaw=90))
                    tesla = self.world.try_spawn_actor(tesla_bp, alt_transform)
                    if tesla:
                        print(f"[TESLA] ✅ 대체 위치에서 스폰 성공: {alt_loc}")
                        self.tesla = tesla
                        self.tesla.set_simulate_physics(True)
                        self.tesla.set_autopilot(False)
                        # ai_vehicles 속성이 없으면 생성
                        if not hasattr(self, 'ai_vehicles'):
                            self.ai_vehicles = []
                        self.ai_vehicles.append(tesla)
                        break

        except Exception as e:
            print(f"테슬라 차량 스폰 실패: {e}")
            import traceback
            traceback.print_exc()

    def setup_traffic_lights_for_scenario(self):
        """교차로 신호등 설정: 좌표 기반 신호등 제어 (Sub3 방식)"""
        try:
            if self._traffic_light_triggered:
                return

            # 플레이어 위치와 현재 waypoint 확인
            player_location = self.player.get_location()
            player_transform = self.player.get_transform()
            current_waypoint = self.world.get_map().get_waypoint(player_location, project_to_road=True)

            # 모든 신호등 찾기
            traffic_lights = self.world.get_actors().filter('traffic.traffic_light')

            # 각 신호등의 정지선 waypoint와의 거리 확인
            min_distance_to_stop = float('inf')
            target_traffic_light = None

            for light in traffic_lights:
                try:
                    # 신호등의 정지선 waypoints 가져오기
                    stop_waypoints = light.get_stop_waypoints()

                    if stop_waypoints:
                        # 현재 차선과 같은 차선의 정지선 찾기
                        same_lane_stops = []
                        if current_waypoint:
                            same_lane_stops = [sw for sw in stop_waypoints
                                             if sw.road_id == current_waypoint.road_id
                                             and sw.lane_id == current_waypoint.lane_id]

                        # 같은 차선이 없으면 모든 정지선 중 가장 가까운 것 선택
                        candidates = same_lane_stops if same_lane_stops else stop_waypoints

                        if candidates:
                            # 가장 가까운 정지선 waypoint 찾기
                            closest_stop = min(candidates, key=lambda sw: player_location.distance(sw.transform.location))
                            distance_to_stop = player_location.distance(closest_stop.transform.location)

                            # 거리 확인 (로깅 제거)

                            # 10m 이내에 도달했으면 트리거
                            if distance_to_stop <= 10.0 and distance_to_stop < min_distance_to_stop:
                                min_distance_to_stop = distance_to_stop
                                target_traffic_light = light

                except Exception as e:
                    pass  # 신호등 처리 실패 시 조용히 넘어감

            # 트리거 조건 만족 시 신호등 제어
            if target_traffic_light:
                print("[TRAFFIC] 신호등 제어 트리거!")

                # 모든 신호등을 빨간불로 설정
                controlled_count = 0
                for light in traffic_lights:
                    try:
                        light.set_state(carla.TrafficLightState.Red)
                        light.set_red_time(10.0)
                        light.freeze(True)  # 고정하여 다른 제어 방해 방지
                        self._controlled_traffic_lights.append(light)
                        controlled_count += 1
                        pass  # 신호등 빨간불 설정 (로깅 제거)
                    except Exception as e:
                        pass  # 신호등 빨간불 설정 실패 시 조용히 넘어감

                self._traffic_light_triggered = True
                self._traffic_light_red_start_time = time.time()

                # 신호등 빨간불 설정 완료 (로깅 제거)
                self.hud.notification("🚦 신호등이 빨간불로 변경되었습니다!", seconds=3.0)

                # 7초 후 모든 신호등을 초록불로 변경하는 타이머 설정
                def auto_green_all_lights():
                    time.sleep(7.0)
                    try:
                        green_count = 0
                        for light in self._controlled_traffic_lights:
                            if light and light.is_alive:
                                light.set_state(carla.TrafficLightState.Green)
                                light.freeze(True)  # 초록불로 고정
                                green_count += 1

                        # 신호등 초록불 변경 완료 (로깅 제거)
                        self.hud.notification("🚦 신호등이 초록불로 변경되었습니다!", seconds=3.0)
                    except Exception as e:
                        pass  # 신호등 초록불 변경 실패 시 조용히 넘어감

                # 백그라운드에서 실행
                import threading
                timer_thread = threading.Thread(target=auto_green_all_lights)
                timer_thread.daemon = True
                timer_thread.start()

        except Exception as e:
            pass  # 신호등 설정 실패 시 조용히 넘어감

    def init_csv_logging(self):
        """CSV 로깅 시스템 초기화 (시나리오 시작 시)"""
        try:
            import csv, pathlib, datetime

            # 현재 작업 디렉토리에 Logs 폴더 생성 (권한 문제 해결)
            log_dir = pathlib.Path('./Logs')
            log_dir.mkdir(parents=True, exist_ok=True)
            csv_fp = log_dir / f'[sub1]_vehicle_data_{datetime.datetime.now():%Y%m%d_%H%M%S}.csv'
            self.csv_file = csv_fp.open('w', newline='')
            self.csv_writer = csv.writer(self.csv_file)

            # CSV 헤더 (선행차 정보 포함)
            self.csv_writer.writerow([
                'frame_id','simulation_timestamp','real_timestamp','steer','throttle','brake',
                'speed',
                'velocity_x','velocity_y','velocity_z',
                'acceleration_x','acceleration_y','acceleration_z',
                'weather_rain',
                'light_state',
                'traffic_light_state',   # 0=Green,1=Red,2=Yellow,-1=Unknown
                'dist_to_tl_stop_wp_m',  # 신호등 정지선까지 거리 (미정이면 NaN)
                'waypoint_x','waypoint_y',
                'loc_x','loc_y','loc_z','yaw','pitch','roll',
                'lane_id','lane_type','is_junction','speed_limit',
                'collision_other_id','collision_impulse','lane_markings',
                'player_stopped','wiper_level',
                'lead_vehicle_id','lead_loc_x','lead_loc_y','lead_loc_z',
                'lead_vel_x','lead_vel_y','lead_vel_z','lead_speed_ms',
                'front_vehicle_stop','stop_task_start_time',
                'lane_invaded','lane_inv_types','lane_inv_colors','lane_inv_time'
            ])

            # 15 Hz 리샘플러/버퍼 상태 (성능 최적화: 50Hz → 15Hz, Sub3 방식)
            self._sample_dt = 1.0 / 15.0  # Sub3와 동일
            self._next_log_t = None
            self._prev_state = None
            self._log_buffer = []
            self._last_flush = time.time()
            self._raw_logging = False

            # Stop task/신호등 추적 상태
            self._stop_task_start_time = None
            self._traffic_prev_state_num = -1
            self._saw_green_since_last_red = False
            self._front_vehicle_prev_speed = {}
            self._front_stop_event_t_sim = None
            self._lead_vehicle_id = None

            self.log_enabled = True
            print("📊 CSV 로깅 시스템 초기화 완료")

        except Exception as e:
            print(f"CSV 로깅 시스템 초기화 실패: {e}")
            self.log_enabled = False

    def next_weather(self, reverse=False):
        self._weather_index += -1 if reverse else 1
        self._weather_index %= len(self._weather_presets)
        preset = self._weather_presets[self._weather_index]
        self.hud.notification('Weather: %s' % preset[1])
        self.player.get_world().set_weather(preset[0])

    def tick(self, clock):
        self.hud.tick(self, clock)

        # === 연습 모드 또는 시작 전: 차량 고정, 시나리오 로직 스킵 ===
        if getattr(self, 'practice_mode', False) or not self.scenario_started:
            try:
                self.player.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0))
            except Exception:
                pass
            return  # 시나리오 로직 모두 스킵

        # === 여기 아래는 '시작 후'에만 실행 ===
        now_wall = time.time()

        # === Sub4 방식: 위치 기반 비 트리거 체크 (50m 이내) ===
        try:
            player_location = self.player.get_location()
            self._check_rain_triggers(player_location)
        except Exception as e:
            pass

        # 🚀 성능 최적화: 내비게이션 HUD를 3프레임마다만 업데이트 (Sub4 방식)
        if not hasattr(self, '_nav_update_counter'):
            self._nav_update_counter = 0
        self._nav_update_counter += 1

        if self._nav_update_counter % 3 == 0:
            # 내비게이션 HUD 업데이트
            if hasattr(self, 'destination_set') and self.destination_set:
                self.update_navigation_hud()

        # 🚀 성능 최적화: 테슬라 스폰 체크를 30프레임마다만 실행
        if not hasattr(self, '_tesla_spawn_counter'):
            self._tesla_spawn_counter = 0
        self._tesla_spawn_counter += 1

        if self._tesla_spawn_counter % 30 == 0:
            # 테슬라 차량 플레이어 근접 시 스폰
            if not hasattr(self, '_tesla_spawned') and self.player and self.player.is_alive:
                player_location = self.player.get_location()
                tesla_spawn_location = self.tesla_start_location

                # 플레이어가 테슬라 스폰 위치 근처(60m)에 있으면 스폰 (기존 30m → 60m으로 2배 증가)
                distance_to_spawn = player_location.distance(tesla_spawn_location)

                if distance_to_spawn < 60.0:
                    self.spawn_tesla_simple()
                    self._tesla_spawned = True

        # 🚀 성능 최적화: 신호등 제어를 10프레임마다만 실행 (Sub4보다 더 최적화)
        if not hasattr(self, '_traffic_light_frame_counter'):
            self._traffic_light_frame_counter = 0
        self._traffic_light_frame_counter += 1

        if self._traffic_light_frame_counter % 10 == 0:
            # 신호등 강제 제어 시나리오 (정면 신호등만 제어, 나머지는 끄기)
            self.setup_traffic_lights_for_scenario()

        # 🚀 성능 최적화: 테슬라 제어를 3프레임마다만 실행
        if not hasattr(self, '_tesla_control_counter'):
            self._tesla_control_counter = 0
        self._tesla_control_counter += 1

        if self._tesla_control_counter % 3 == 0:
            # 테슬라 차량 제어 (직진 → 정지 → 자동 주행 재개)
            if self.tesla and self.tesla.is_alive:
                try:
                    current_location = self.tesla.get_location()

                    if self.tesla_stage == 0:  # 직진 중
                        # 목표 위치까지의 거리 계산
                        distance_to_target = current_location.distance(self.tesla_target_location)

                        if distance_to_target > 5.0:  # 아직 도착하지 않음 - 계속 직진
                            # Y축으로 직진 (throttle만 적용, steer=0으로 직진 유지)
                            self.tesla.apply_control(carla.VehicleControl(
                                throttle=0.4,  # 적당한 속도
                                brake=0.0,
                                steer=0.0,     # 직진 (좌우 조향 없음)
                                hand_brake=False
                            ))
                        else:  # 목표 도착 - 정지
                            self.tesla.apply_control(carla.VehicleControl(
                                throttle=0.0,
                                brake=0.3,     # 부드러운 정지
                                steer=0.0,
                                hand_brake=False
                            ))
                            self.tesla_stage = 1  # 정지 상태
                            self.hud.notification("✅ 테슬라 목표 도착!", seconds=2.0)

                            # 3초 후 자동 주행 재개를 위한 타이머 설정
                            if not hasattr(self, '_tesla_resume_timer'):
                                self._tesla_resume_timer = time.time() + 3.0

                    elif self.tesla_stage == 1:  # 정지 상태
                        # 타이머 확인하여 자동 주행 재개
                        if hasattr(self, '_tesla_resume_timer') and time.time() > self._tesla_resume_timer:
                            self.tesla_stage = 2  # 자동 주행 재개
                            self.tesla.set_autopilot(True)  # CARLA 기본 autopilot 활성화
                            self.hud.notification("🚗 테슬라 자동 주행 재개!", seconds=2.0)
                            delattr(self, '_tesla_resume_timer')

                    elif self.tesla_stage == 2:  # 자동 주행 중
                        # 자동 주행 상태 유지 (CARLA autopilot이 제어)
                        pass

                except Exception as e:
                    print(f"[TESLA] 제어 오류: {e}")
                    import traceback
                    traceback.print_exc()

        # 🚀 성능 최적화: AI 차량 스폰을 한 번만 실행 (이미 spawn_fixed_ai_vehicles에서 체크하지만 명시적으로)
        if not hasattr(self, '_ai_spawn_attempted'):
            self.spawn_fixed_ai_vehicles()
            self._ai_spawn_attempted = True

        # 특정 차량 스폰 (플레이어가 특정 위치에 도달했을 때)
        # if not hasattr(self, 'specific_vehicles_triggered'):
        #     player_location = self.player.get_location()
        #     trigger_location = carla.Location(x=280.0, y=-220.0, z=0.0)
        #
        #     if player_location.distance(trigger_location) <= 10.0:
        #         print("🎯 특정 차량 스폰 트리거!")
        #         self.spawn_specific_vehicles()
        #         self.specific_vehicles_triggered = True

        # === Traffic Light Cycle Force Override (지속 적용) ===
        # self._light_cycle_apply_counter += 1
        # if self._light_cycle_apply_counter % 300 == 0:  # 300틱마다 재적용 (15Hz에서 약 20초마다)
        #     try:
        #         for tl in self.world.get_actors().filter('traffic.traffic_light'):
        #             tl.set_red_time(2.0)     # 빨간불 2초 (단축)
        #             tl.set_yellow_time(2.0)  # 노란불 2초 (단축)
        #             tl.set_green_time(10.0)  # 초록불 10초 (증가)
        #         print("🚦 신호등 주기 강제 적용 완료: R=2s, Y=2s, G=10s")
        #     except Exception as e:
        #         print(f"[경고] 신호등 주기 변경 실패: {e}")

        # 🚀 성능 최적화: AI 차량 속도 업데이트를 60프레임마다만 실행 (Sub4 방식)
        if not hasattr(self, '_ai_speed_update_counter'):
            self._ai_speed_update_counter = 0
        self._ai_speed_update_counter += 1

        if self._ai_speed_update_counter % 60 == 0:
            # === 제한속도 변화 감지 시에만 속도 업데이트 ===
            for v in list(self.ai_vehicles):
                self._maybe_update_speed_for_limit_change(v)

        # === 원형 감속/정지 존 업데이트 (0.5초마다) ===
        # 병목존 비활성화 (이 시나리오에서는 불필요)
        # if getattr(self, 'enable_bottleneck_zone', False):
        #     self.update_bottleneck_zone(period=0.5, cruise_kmh=80.0, slow_kmh=25.0, crawl_kmh=5.0)

        # ────────────────────────────────────────────
        # CSV 로깅 시스템 (15 Hz 리샘플 + 버퍼링 - Sub3 방식)
        # ────────────────────────────────────────────
        # 시작 전엔 로깅 스킵
        if not self.scenario_started or not self.log_enabled:
            return
        # --- 기본 측정 ---
        snap = self.world.get_snapshot()
        frame_id = snap.frame
        simulation_timestamp = snap.timestamp.elapsed_seconds
        now_wall = time.time()
        real_timestamp = now_wall

        t = self.player.get_transform()
        rot = t.rotation
        vel = self.player.get_velocity()
        acc = self.player.get_acceleration()
        speed_ms = math.sqrt(vel.x**2 + vel.y**2 + vel.z**2)

        # 날씨/라이트
        weather = self.world.get_weather()
        rain = weather.precipitation
        light_state = int(self.player.get_light_state())

        # 신호등 상태값 정수화(0=G,1=R,2=Y,-1=없음)
        def _tl_state_num_of(actor):
            try:
                st = actor.get_state()
            except Exception:
                return -1
            if st == carla.TrafficLightState.Green: return 0
            if st == carla.TrafficLightState.Red: return 1
            if st == carla.TrafficLightState.Yellow: return 2
            return -1

        tl_actor = None
        try:
            tl_actor = self.player.get_traffic_light()
        except Exception:
            tl_actor = None
        traffic_light_state_num = _tl_state_num_of(tl_actor) if tl_actor else -1

        # Green 본 뒤 Red로 바뀌는 순간을 stop-task 시작으로 기록
        if traffic_light_state_num == 0:
            self._saw_green_since_last_red = True
        if traffic_light_state_num == 1 and self._traffic_prev_state_num != 1:
            if self._saw_green_since_last_red and self._stop_task_start_time is None:
                self._stop_task_start_time = simulation_timestamp
            self._saw_green_since_last_red = False
        self._traffic_prev_state_num = traffic_light_state_num

        # --- Distance to the traffic light stop waypoint (meters) -------------------
        wp = self.world.get_map().get_waypoint(t.location, project_to_road=True)

        stop_wp_xy = (float('nan'), float('nan'))
        dist_to_stop_wp = float('nan')

        # 폴백 계산은 10프레임마다만 새로 돌려서 성능 절약
        if not hasattr(self, '_tl_guess_counter'):
            self._tl_guess_counter = 0
            self._cached_tl_guess = (float('nan'), None, None)

        self._tl_guess_counter += 1
        should_update_guess = (self._tl_guess_counter % 10 == 0)

        # 1) 실제로 영향을 주는 신호등의 stop waypoint 사용 (가장 정확)
        if tl_actor:
            try:
                stops = tl_actor.get_stop_waypoints()
                if stops:
                    candidates = stops
                    if wp:
                        same_lane = [sw for sw in stops
                                     if sw.road_id == wp.road_id and sw.lane_id == wp.lane_id]
                        if same_lane:
                            candidates = same_lane
                    cur_loc = t.location
                    best_wp = min(candidates, key=lambda sw: cur_loc.distance(sw.transform.location))
                    sw_loc = best_wp.transform.location
                    stop_wp_xy = (sw_loc.x, sw_loc.y)
                    dist_to_stop_wp = cur_loc.distance(sw_loc)
            except Exception:
                pass  # 안전하게 무시

        # 2) 폴백: 아직 트리거 범위 외라 tl_actor가 없거나 거리를 못 구했을 때
        if not math.isfinite(dist_to_stop_wp):
            if should_update_guess:
                # 10프레임마다만 새로운 추정 계산
                self._cached_tl_guess = _nearest_tl_stop_ahead(
                    t.location, t.get_forward_vector(), wp, max_dist=120.0, lateral_tol=4.0
                )
            guess_d, guess_loc, _guess_light = self._cached_tl_guess
            if math.isfinite(guess_d) and guess_loc is not None:
                stop_wp_xy = (guess_loc.x, guess_loc.y)
                dist_to_stop_wp = guess_d
        # ---------------------------------------------------------------------------

        # 🚀 Sub3 방식: 선행 차량 탐지를 2프레임마다만 실행 (성능 최적화)
        front_stop_now = 0
        ego_loc = t.location
        ego_fwd = t.get_forward_vector()
        lead = None
        lead_id, lead_loc, lead_vel3, lead_spd = -1, (float('nan'),)*3, (float('nan'),)*3, float('nan')

        # Detect lead vehicle only every 2 frames (Sub3 방식)
        if not hasattr(self, '_lead_detection_counter'):
            self._lead_detection_counter = 0
        self._lead_detection_counter += 1

        if self._lead_detection_counter % 2 == 0:  # Execute only every 2 frames
            try:
                vehicles = self.world.get_actors().filter('vehicle.*')
                best_dist = 1e9
                for v in vehicles:
                    if v.id == self.player.id:
                        continue
                    rel = v.get_location() - ego_loc
                    if (ego_fwd.x*rel.x + ego_fwd.y*rel.y + ego_fwd.z*rel.z) <= 0:
                        continue
                    d = math.sqrt(rel.x**2 + rel.y**2 + rel.z**2)
                    if d < 40.0 and d < best_dist:
                        best_dist = d
                        lead = v
            except Exception:
                lead = None
        else:
            # Use cached lead vehicle information
            lead = getattr(self, '_cached_lead', None)

        # Cache lead vehicle information
        self._cached_lead = lead

        if lead is not None and lead.is_alive:
            self._lead_vehicle_id = lead.id
            vel_lead = lead.get_velocity()
            spd_lead = math.sqrt(vel_lead.x**2 + vel_lead.y**2 + vel_lead.z**2)
            loc_lead = lead.get_location()
            lead_id  = lead.id
            lead_loc = (loc_lead.x, loc_lead.y, loc_lead.z)
            lead_vel3= (vel_lead.x, vel_lead.y, vel_lead.z)
            lead_spd = spd_lead

            prev = self._front_vehicle_prev_speed.get(lead.id, spd_lead)
            if prev > 2.0 and spd_lead < 0.3:
                front_stop_now = 1
                self._front_stop_event_t_sim = simulation_timestamp
                if self._stop_task_start_time is None:
                    self._stop_task_start_time = simulation_timestamp
            self._front_vehicle_prev_speed[lead.id] = spd_lead
        else:
            self._lead_vehicle_id = None

        # 가장 가까운 웨이포인트/차선 정보
        wp = self.world.get_map().get_waypoint(t.location, project_to_road=True)
        lane_loc = wp.transform.location if wp else carla.Location(0,0,0)
        lane_id = wp.lane_id if wp else 0
        lane_type = str(wp.lane_type) if wp else ''
        is_junc = int(wp.is_junction) if wp else 0
        speed_lim = self.player.get_speed_limit()

        # === 제한 속도 30km/h를 60km/h로 변환 (CSV 로깅용) ===
        if speed_lim and abs(speed_lim - 30.0) < 1.0:  # 30km/h (±1 오차 허용)
            speed_lim = 60.0

        # 제어 입력
        control = self.player.get_control()
        can_steer, can_thr, can_brk = control.steer, control.throttle, control.brake

        # 충돌/차선 월드 상태
        collision_data = getattr(self.world, 'collision_state', {'other_id': -1, 'impulse': 0.0})
        lane_data = getattr(self.world, 'lane_state', {'markings': ''})

        # 보조 플래그들(없으면 0)
        player_stopped = 1 if speed_ms < 0.28 else 0   # 1 km/h 미만
        wiper_level = getattr(getattr(self, 'controller', None), '_wiper_level', 0)

        # --- 보간/리샘플을 위한 패킹 ---
        def _pack_state():
            return {
                't': simulation_timestamp,
                'loc': (t.location.x, t.location.y, t.location.z),
                'ypr': (rot.yaw, rot.pitch, rot.roll),
                'vel': (vel.x, vel.y, vel.z),
                'acc': (acc.x, acc.y, acc.z),
                'speed_ms': speed_ms,
                'wp_xy': (lane_loc.x, lane_loc.y),
                'lane_id': lane_id, 'lane_type': lane_type, 'is_junc': is_junc,
                'speed_lim': speed_lim,
                'ctrl': (can_steer, can_thr, can_brk),
                'rain': rain,
                'light_state': light_state,
                'tl_state_num': traffic_light_state_num,
                'collision': (collision_data['other_id'], collision_data['impulse']),
                'lane_mark': lane_data['markings'],
                'player_stopped': player_stopped,
                'wiper_level': wiper_level
            }

        def _lerp(a,b,x): return a + (b-a)*x
        def _lerp_tuple(a,b,x): return tuple(_lerp(u,v,x) for u,v in zip(a,b))

        state_cur = _pack_state()

        # attach lead features (nearest-hold; 굳이 보간 안함)
        state_cur['lead_id'] = lead_id
        state_cur['lead_loc'] = lead_loc
        state_cur['lead_vel'] = lead_vel3
        state_cur['lead_speed_ms'] = lead_spd

        # attach traffic light features
        state_cur['stop_wp_xy'] = stop_wp_xy
        state_cur['dist_to_stop_wp_m'] = dist_to_stop_wp



        if self._next_log_t is None:
            self._next_log_t = simulation_timestamp
            self._prev_state = state_cur

        # --- 20 Hz 균일 시계열 생성 ---
        t0 = self._prev_state['t']; t1 = state_cur['t']
        if t1 > t0 + 1e-9:
            while self._next_log_t <= t1 + 1e-12:
                alpha = 0.0 if t1==t0 else max(0.0, min(1.0, (self._next_log_t - t0)/(t1 - t0)))
                loc = _lerp_tuple(self._prev_state['loc'], state_cur['loc'], alpha)
                ypr = _lerp_tuple(self._prev_state['ypr'], state_cur['ypr'], alpha)
                vel3 = _lerp_tuple(self._prev_state['vel'], state_cur['vel'], alpha)
                acc3 = _lerp_tuple(self._prev_state['acc'], state_cur['acc'], alpha)
                spd = _lerp(self._prev_state['speed_ms'], state_cur['speed_ms'], alpha)
                wp2 = _lerp_tuple(self._prev_state['wp_xy'], state_cur['wp_xy'], alpha)
                steer,thr,brk = state_cur['ctrl']

                fv_stop = 0
                if self._front_stop_event_t_sim is not None:
                    if abs(self._next_log_t - self._front_stop_event_t_sim) <= (self._sample_dt*0.5):
                        fv_stop = 1

                # ─ Lane Invasion: 1) 큐 우선 소비 ─
                if getattr(self, '_lane_inv_queue', None) and self._lane_inv_queue:
                    _tsec, _types, _colors = self._lane_inv_queue.popleft()
                    csv_lane_invaded = 1
                    csv_lane_types   = '|'.join(_types)
                    csv_lane_colors  = '|'.join(_colors) if _colors else ''
                    csv_lane_time    = f'{_tsec:.3f}'
                else:
                    # 2) 래치 폴백: 현재 균등로그 시간(self._next_log_t)이 래치 구간 안이면 1로 기록
                    ls = getattr(self.world, 'lane_state', None)
                    latched = False
                    if ls:
                        latch_until = ls.get('latch_until', 0.0)
                        if latch_until >= self._next_log_t:
                            latched = True
                    if latched and ls:
                        csv_lane_invaded = 1
                        csv_lane_types   = '|'.join(ls.get('types', [])) or ls.get('markings', '')
                        csv_lane_colors  = '|'.join(ls.get('colors', []))
                        csv_lane_time    = f"{ls.get('tsec', 0):.3f}"
                        # 같은 이벤트를 계속 찍지 않도록 dirty를 한 번 비워줌
                        if ls.get('dirty', False) and self._next_log_t >= ls.get('tsec', 0):
                            ls['dirty'] = False
                    else:
                        csv_lane_invaded = 0
                        csv_lane_types   = 'NA'
                        csv_lane_colors  = 'NA'
                        csv_lane_time    = 'NA'

                # distance to TL stop waypoint at this interpolated pose
                stop_dist = state_cur.get('dist_to_stop_wp_m', float('nan'))
                if 'stop_wp_xy' in state_cur and not any(math.isnan(v) for v in state_cur['stop_wp_xy']):
                    try:
                        dx = loc[0] - state_cur['stop_wp_xy'][0]
                        dy = loc[1] - state_cur['stop_wp_xy'][1]
                        stop_dist = math.hypot(dx, dy)
                    except Exception:
                        pass

                row = [
                    frame_id,
                    self._next_log_t,
                    time.time(),
                    steer, thr, brk,
                    spd,
                    *vel3,
                    *acc3,
                    state_cur['rain'],
                    state_cur['light_state'],
                    state_cur['tl_state_num'],
                    stop_dist,
                    *wp2,
                    *loc, *ypr,
                    state_cur['lane_id'], state_cur['lane_type'], state_cur['is_junc'],
                    state_cur['speed_lim'],
                    state_cur['collision'][0], state_cur['collision'][1],
                    state_cur['lane_mark'],
                    state_cur['player_stopped'], state_cur['wiper_level'],
                    state_cur['lead_id'], *state_cur['lead_loc'], *state_cur['lead_vel'], state_cur['lead_speed_ms'],
                    fv_stop,
                    (self._stop_task_start_time if self._stop_task_start_time is not None else ''),
                    csv_lane_invaded, csv_lane_types, csv_lane_colors, csv_lane_time
                ]
                self._log_buffer.append(row)
                self._next_log_t += self._sample_dt

        # 주기적 플러시(0.5초)
        if self._log_buffer and (now_wall - self._last_flush > 0.5):
            self.csv_writer.writerows(self._log_buffer)
            self._log_buffer.clear()
            self._last_flush = now_wall

        self._prev_state = state_cur

        # === [NEW] 목적지 도달 → "Scenario finished. Press O (Circle) to exit." ===
        if self._arrived_flag and not self.await_exit and self.scenario_started:
            self.await_exit = True
            self.hud.show_center_overlay("Scenario finished.\nPress O (Circle) to exit.", dim_alpha=180)

    def render(self, display):
        self.camera_manager.render(display)
        self.hud.render(display, self)  # ← world 전달

    def _check_rain_triggers(self, player_location):
        """Sub4 방식: 위치 기반 비 트리거 체크 (50m 이내 접근 시)"""
        try:
            # 1. 비 시작 트리거
            if not self.rain_started:
                distance_to_rain_trigger = player_location.distance(self.rain_trigger_location)

                if distance_to_rain_trigger <= self.rain_trigger_radius:
                    print(f"🌧️ 비 시작 트리거! (거리: {distance_to_rain_trigger:.1f}m)")
                    self._start_rain()
                    self.rain_started = True

            # 2. 비 그침 트리거
            elif self.rain_started and not self.rain_stopped:
                distance_to_rain_stop = player_location.distance(self.rain_stop_location)

                if distance_to_rain_stop <= self.rain_stop_radius:
                    print(f"☀️ 비 그침 트리거! (거리: {distance_to_rain_stop:.1f}m)")
                    self._stop_rain()
                    self.rain_stopped = True

        except Exception as e:
            print(f"비 트리거 체크 오류: {e}")

    def _start_rain(self):
        """비 시작 (Sub4 방식)"""
        try:
            rain_weather = carla.WeatherParameters(
                cloudiness=90.0,
                precipitation=70.0,
                precipitation_deposits=60.0,
                wind_intensity=50.0,
                sun_azimuth_angle=200.0,
                sun_altitude_angle=5.0,
                fog_density=0.2
            )
            self.world.set_weather(rain_weather)
            self.hud.notification("🌧️ Rain started", seconds=3.0)
            print("[WEATHER] Rain started (location-based trigger)")
        except Exception as e:
            print(f"비 시작 실패: {e}")

    def _stop_rain(self):
        """비 그침 (Sub4 방식)"""
        try:
            clear_weather = carla.WeatherParameters.ClearNoon
            clear_weather.precipitation = 0.0
            clear_weather.precipitation_deposits = 0.0
            self.world.set_weather(clear_weather)
            self.hud.notification("☀️ Rain stopped", seconds=3.0)
            print("[WEATHER] Rain stopped (location-based trigger)")
        except Exception as e:
            print(f"비 그침 실패: {e}")

    def destroy(self):
        sensors = [
            self.camera_manager.sensor,
            self.collision_sensor.sensor,
            self.lane_invasion_sensor.sensor,
            self.gnss_sensor.sensor]
        for sensor in sensors:
            if sensor is not None:
                sensor.stop()
                sensor.destroy()

        # AI 차량들 정리
        if hasattr(self, 'ai_vehicles'):
            for vehicle in self.ai_vehicles:
                if vehicle is not None and vehicle.is_alive:
                    vehicle.destroy()

        # 특정 차량들 정리
        if hasattr(self, 'specific_vehicles'):
            for vehicle in self.specific_vehicles:
                if vehicle is not None and vehicle.is_alive:
                    vehicle.destroy()

        # 테슬라 차량 정리
        if hasattr(self, 'tesla') and self.tesla and self.tesla.is_alive:
            self.tesla.destroy()
            self.tesla = None

        # Flush remaining buffered rows
        if hasattr(self, '_log_buffer') and self._log_buffer:
            try:
                self.csv_writer.writerows(self._log_buffer)
            except Exception:
                pass

        # CSV 파일 닫기
        if hasattr(self, 'csv_file'):
            self.csv_file.close()

        if self.player is not None:
            self.player.destroy()

    def setup_navigation(self):
        """내비게이션 경로 설정 (Sub3 방식 적용)"""
        try:
            # 좌표가 유효한지 확인
            spawn_waypoint = self.world.get_map().get_waypoint(self.spawn_location)
            dest_waypoint = self.world.get_map().get_waypoint(self.destination_location)

            if not spawn_waypoint:
                self.hud.notification(f'시작점이 유효하지 않습니다: {self.spawn_location}')
                return

            if not dest_waypoint:
                self.hud.notification(f'목적지가 유효하지 않습니다: {self.destination_location}')
                return

            # Global Route Planner 초기화
            self.route_planner = GlobalRoutePlanner(self.world.get_map(), 2.0)

            # ★ Sub3 방식: 멀티-스톱 경로 설정 (스폰 위치 추가로 초반 길안내 정확도↑)
            stops = [
                self.spawn_location,                        # 0번째: 스폰 위치 (초반 길안내 정확도↑)
                carla.Location(x=285.8, y=-235.4, z=0.5),   # 1번째: 시작 지점
                carla.Location(x=299.6, y=-246.7, z=0.5),   # 2번째: 신호등 위치
                carla.Location(x=298.8, y=-245.7, z=0.5),   # 3번째: 교차로
                carla.Location(x=349.0, y=-193.2, z=0.5),   # 4번째: 테슬라 위치
                carla.Location(x=282.0, y=-172.7, z=0.5),   # 5번째: 이미지1 좌표
                carla.Location(x=224.1, y=-173.0, z=0.5),   # 6번째: 이미지2 좌표
                carla.Location(x=75.7, y=-173.6, z=0.5),    # 7번째: 이미지3,4 좌표 (비 시작!)
                carla.Location(x=202.4, y=-323.4, z=0.5),   # 8번째: 비 그침 지점
                carla.Location(x=213.5, y=-306.4, z=0.5),   # 9번째: 좌회전 지점
                carla.Location(x=255.5, y=-261.0, z=0.5),   # 10번째: 최종 목적지 (우회전 후 종료!)
            ]
            self._set_multi_stop_route(stops)

            # 디버그: 경로 설정 확인
            print(f"🔍 DEBUG: Route setup completed")
            print(f"  - route length: {len(self.route) if self.route else 0}")
            print(f"  - route_points length: {len(self.route_points) if self.route_points else 0}")
            print(f"  - destination_set: {self.destination_set}")
            print(f"  - current_route_index: {self.current_route_index}")

            # 시작 포인트 라벨(선택)
            if self.route_points:
                self.world.debug.draw_string(self.route_points[0] + carla.Location(z=0.5),
                                             "ROUTE_START", draw_shadow=False,
                                             color=carla.Color(255,255,0), life_time=2.0)
        except Exception as e:
            self.hud.notification(f'내비게이션 설정 오류: {str(e)}')
            print(f"상세 오류: {e}")

    def _set_multi_stop_route(self, stops):
        """
        stops: [경유지1, 경유지2, ... , 최종목적지]
        현재 위치 → 각 stop 으로 이어지는 도로 경로를 연결해서 self.route_points에 저장
        """
        if not self.route_planner:
            self.route_planner = GlobalRoutePlanner(self.world.get_map(), 2.0)

        self.route_points = []
        self.route = []  # 전체 경로를 저장 (HUD 인덱스 계산용)

        # [NEW] reset multi-stop state
        self._stops_queue = list(stops)
        self._final_destination = stops[-1]
        self._current_stop_idx = 0
        self._stop_end_indices = []

        cur = self.player.get_location()
        for k, dest in enumerate(stops):
            seg = self.route_planner.trace_route(cur, dest)
            # 시각화용 포인트 연결
            self.route_points += [wp.transform.location for (wp, _) in seg]
            # 전체 경로를 self.route에 누적 저장
            self.route += seg
            cur = dest
            # [NEW] 이 세그먼트가 끝나는 전역 인덱스 기록
            self._stop_end_indices.append(len(self.route) - 1)

        # HUD update settings
        self.destination_set = True
        self.current_route_index = 0

        # [CHANGED] '다음 경유지'를 현재 목적지로
        self.destination_location = self._stops_queue[0]

        self.hud.notification(
            f'Route set: {len(self.route_points)} pts, {len(self._stops_queue)} stops (next: #1)'
        )

    def _advance_route_index(self, current_location):
        """가까운 전방 경로점을 찾아 current_route_index를 안정적으로 갱신"""
        if not self.route_points:
            return
        n = len(self.route_points)
        start = self.current_route_index
        end   = min(start + 20, n-1)  # 윈도우

        # 차량 전방 벡터
        fwd = self.player.get_transform().get_forward_vector()
        best_idx = start
        best_d   = 1e9

        for i in range(start, end+1):
            p = self.route_points[i]
            v = p - current_location
            # 전방성: dot<0 이면 뒤쪽 → 스킵 (약간의 오차 허용)
            dot = v.x*fwd.x + v.y*fwd.y + v.z*fwd.z
            if dot < -2.0:
                continue
            d = math.sqrt(v.x*v.x + v.y*v.y + v.z*v.z)
            if d < best_d:
                best_d = d
                best_idx = i

        # 가까운 전방점으로 점프
        if best_idx > self.current_route_index:
            self.current_route_index = best_idx

        # 충분히 가까우면 한 칸 더 전진(하드 스킵)
        if best_d < 3.0 and self.current_route_index < n-1:
            self.current_route_index += 1

        # 오프루트 감지(너무 멀다)
        if best_d > 12.0:
            self._offroute_frames = getattr(self, "_offroute_frames", 0) + 1
        else:
            self._offroute_frames = 0

    def _replan_if_offroute(self):
        if not getattr(self, "_offroute_frames", 0) > 120:
            return
        # 향해야 할 사용자 경유지(남아있으면 그쪽, 아니면 최종 목적지)
        target = self.waypoints[self.current_waypoint_index] if self.current_waypoint_index < len(self.waypoints) else self.waypoints[-1]
        try:
            current_location = self.player.get_location()
            new_route = self.route_planner.trace_route(current_location, target)
            if new_route and len(new_route) > 0:
                self.route = new_route
                self.route_points = [wp.transform.location for (wp, _) in new_route]
                self.current_route_index = 0
                self._offroute_frames = 0
                # 재계획 완료 (경로선은 매 프레임 자동 갱신됨)
                print("[NAV] 오프루트 감지 → 재계획 완료")
            else:
                print("[NAV] 재계획 실패(경로 없음)")
        except Exception as e:
            print(f"[NAV] 재계획 오류: {e}")

    def update_navigation_hud(self):
        if not self.destination_set or not self.route_points:
            return

        loc = self.player.get_location()

        # (a) 경로 인덱스 전진
        self._advance_route_index(loc)
        self._replan_if_offroute()

        # (b) 사용자 경유지 통과 판정(근접 감지 + 멀어짐 감지)
        if self.current_waypoint_index < len(self.waypoints):
            tgt = self.waypoints[self.current_waypoint_index]
            current_distance = loc.distance(tgt)

            # 근접 감지 상태 초기화
            if not hasattr(self, '_waypoint_approach_state'):
                self._waypoint_approach_state = {'entered_50m': False, 'closest_distance': float('inf')}

            # 50m 내 진입 감지
            if current_distance <= 50.0 and not self._waypoint_approach_state['entered_50m']:
                self._waypoint_approach_state['entered_50m'] = True
                print(f"🎯 Waypoint {self.current_waypoint_index}에 50m 내 진입 (거리: {current_distance:.1f}m)")

            # 가장 가까운 거리 업데이트
            if self._waypoint_approach_state['entered_50m']:
                if current_distance < self._waypoint_approach_state['closest_distance']:
                    self._waypoint_approach_state['closest_distance'] = current_distance

                # 🔥 핵심 수정: 50m 내 진입 후 다시 50m 이상으로 올라가면 → 다음 waypoint로 전환
                if current_distance > 50.0:
                    if self.current_waypoint_index < len(self.waypoints)-1:
                        print(f"✅ Waypoint {self.current_waypoint_index}/{len(self.waypoints)-1} 통과 (50m 이상으로 멀어짐, 현재 거리: {current_distance:.1f}m)")
                        print(f"📍 다음 목표: Waypoint {self.current_waypoint_index + 1} - {self.waypoints[self.current_waypoint_index + 1]}")
                        self.current_waypoint_index += 1
                        # 상태 초기화
                        self._waypoint_approach_state = {'entered_50m': False, 'closest_distance': float('inf')}

                # 대안: 가장 가까운 지점에서 15m 이상 멀어지면 → 다음 waypoint로 전환 (더 유연한 조건)
                elif current_distance > self._waypoint_approach_state['closest_distance'] + 15.0:
                    if self.current_waypoint_index < len(self.waypoints)-1:
                        print(f"✅ Waypoint {self.current_waypoint_index}/{len(self.waypoints)-1} 통과 (가장 가까운 지점에서 15m 이상 멀어짐, 현재 거리: {current_distance:.1f}m)")
                        print(f"📍 다음 목표: Waypoint {self.current_waypoint_index + 1} - {self.waypoints[self.current_waypoint_index + 1]}")
                        self.current_waypoint_index += 1
                        # 상태 초기화
                        self._waypoint_approach_state = {'entered_50m': False, 'closest_distance': float('inf')}

            # 기존 로직: 30m 내 직접 통과
            elif current_distance < 30.0 and self.current_waypoint_index < len(self.waypoints)-1:
                print(f"✅ Waypoint {self.current_waypoint_index}/{len(self.waypoints)-1} 직접 통과")
                print(f"📍 다음 목표: Waypoint {self.current_waypoint_index + 1} - {self.waypoints[self.current_waypoint_index + 1]}")
                self.current_waypoint_index += 1
                # 상태 초기화
                self._waypoint_approach_state = {'entered_50m': False, 'closest_distance': float('inf')}

        # (c) 방향 지시(차량→3개 앞 경로점 벡터 기준)
        direction = "Continue"
        if self.current_route_index < len(self.route_points)-1:
            ahead_idx = min(self.current_route_index + 3, len(self.route_points)-1)
            ahead     = self.route_points[ahead_idx]
            vec       = ahead - loc
            target_yaw = math.degrees(math.atan2(vec.y, vec.x))

            veh_yaw = self.player.get_transform().rotation.yaw
            diff = target_yaw - veh_yaw
            while diff > 180:  diff -= 360
            while diff < -180: diff += 360
            a = abs(diff)

            # 속도에 따른 관용도(정지 시 더 관대)
            v = self.player.get_velocity()
            speed = math.sqrt(v.x*v.x + v.y*v.y + v.z*v.z)

            if speed < 1.0:
                if a < 35:   direction = "Continue"
                elif a < 70: direction = "Turn Left" if diff > 0 else "Turn Right"
                else:        direction = "Sharp Left" if diff > 0 else "Sharp Right"
            else:
                if a < 25:   direction = "Continue"
                elif a < 60: direction = "Turn Left" if diff > 0 else "Turn Right"
                else:        direction = "Sharp Left" if diff > 0 else "Sharp Right"

        # 목적지까지 거리/표시 갱신
        final_dest = self.waypoints[-1]
        self.nav_distance = loc.distance(final_dest)
        if self.nav_distance < 20.0:
            direction = "Arriving"

        # === 최종 waypoint 20m 이내 도달 시 시나리오 종료 ===
        if hasattr(self, 'current_waypoint_index') and self.current_waypoint_index >= 10:
            # 마지막 waypoint(11번째, 인덱스 10)까지의 거리 확인
            final_waypoint = self.waypoints[-1]  # 최종 목적지
            distance_to_final = loc.distance(final_waypoint)

            if distance_to_final <= 20.0:
                if not self._arrived_flag:
                    self._arrived_flag = True
                    print(f"🎯 최종 목적지 20m 이내 도달! (거리: {distance_to_final:.1f}m) 시나리오 완료!")

        self.nav_direction = direction
        self.nav_waypoint_info = f'{self.current_waypoint_index}/{len(self.waypoints)-1}'

        # 디버그: 내비게이션 상태 확인 (성능을 위해 주석 처리)
        # if direction != "Continue":
        #     print(f"🔍 NAV DEBUG: direction='{direction}', waypoint_info='{self.nav_waypoint_info}'")

        # === Sub3 방식: RoadOption 기반 상세 안내 (거리 포함) ===
        # 1) 기본값을 'Go Straight'로 통일
        next_text = "Go Straight"
        next_dist = self.nav_distance
        found = False

        # route[j][1] 이 RoadOption (LANEFOLLOW 제외한 첫 기동을 검색)
        for j in range(self.current_route_index + 1, len(self.route)):
            opt = self.route[j][1]
            name = getattr(opt, "name", str(opt)).upper()
            if "LANE" in name and "FOLLOW" in name:
                continue
            maneuver = self._roadopt_to_text(opt)
            dist_to_maneuver = self._distance_along_route(loc, self.current_route_index, j)

            # ★★ 차선 변경은 300m 이내에서만 안내 (그 외는 직진으로 표시) ★★
            if "Change Lane" in maneuver and dist_to_maneuver > 300.0:
                continue  # 300m 이상 떨어진 차선 변경은 스킵하고 계속 검색

            next_text = maneuver
            next_dist = dist_to_maneuver
            found = True
            break

        # 2) 안내 문구 포맷 규칙 (Sub3와 동일)
        def _format_nav_text(text: str, dist_m: float) -> str:
            # 모든 안내에 거리 표시 (직진 포함)
            if math.isfinite(dist_m) and dist_m > 1.0:
                return f"{text} in {int(max(dist_m, 0))} m"
            elif math.isfinite(dist_m) and dist_m <= 1.0:
                return f"{text} now"
            # 거리 정보가 없으면 그대로
            return text

        # 3) 최종 HUD 텍스트 (메시지 사라짐 효과 제거)
        self.nav_next_text = _format_nav_text(next_text, next_dist)
        self.nav_next_distance = float(next_dist) if math.isfinite(next_dist) else 0.0
        self.nav_direction = next_text  # 기본 방향도 업데이트

    def _roadopt_to_text(self, opt) -> str:
        """GlobalRoutePlanner의 road option을 안내 문구로 변환 (Sub3와 동일)"""
        name = getattr(opt, "name", str(opt)).upper()
        if "CHANGELANELEFT" in name:  return "Change Lane Left"
        if "CHANGELANERIGHT" in name: return "Change Lane Right"
        if "SLIGHT" in name and "LEFT" in name:   return "Slight Left"
        if "SLIGHT" in name and "RIGHT" in name:  return "Slight Right"
        if "LEFT" in name and "SLIGHT" not in name:   return "Turn Left"
        if "RIGHT" in name and "SLIGHT" not in name:  return "Turn Right"
        # 직진류는 전부 통일
        if "STRAIGHT" in name or "LANEFOLLOW" in name:
            return "Go Straight"
        # 그 외(슬립로 등)만 Continue 유지
        return "Continue"

    def _distance_along_route(self, cur_loc, i0, i1) -> float:
        """현재 위치→i0까지 직선거리 + i0~i1 경로 거리 합산"""
        if not self.route or i0 >= len(self.route):
            return float("inf")
        d = cur_loc.distance(self.route[i0][0].transform.location)
        for k in range(i0, min(i1, len(self.route)-1)):
            a = self.route[k][0].transform.location
            b = self.route[k+1][0].transform.location
            d += a.distance(b)
        return d

    def _predict_turn_ahead(self, cur_idx, seg_end_idx, max_scan_m=250.0):
        """
        현재 위치(cur_idx) 이후 ~ seg_end_idx까지 경로를 훑으면서
        ▶ 가장 가까운 '교차로 시작 지점'을 찾고
        ▶ 교차로 전후의 진행 각(yaw)을 비교해 좌/우/슬라이트를 예측
        return: (text, dist_m)  예: ("Turn Left", 123.4) 또는 (None, inf)
        """
        if not self.route or cur_idx >= len(self.route) - 2:
            return None, float('inf')

        # 누적거리 계산 준비
        def seg_len(a_idx, b_idx):
            a = self.route[a_idx][0].transform.location
            b = self.route[b_idx][0].transform.location
            return a.distance(b)

        total_d = 0.0
        i = cur_idx

        # 1) 교차로 시작 인덱스 찾기
        j_junc_start = None
        yaw_before = None
        while i < seg_end_idx and total_d <= max_scan_m and i < len(self.route) - 1:
            wp_i = self.route[i][0]
            wp_n = self.route[i+1][0]
            total_d += seg_len(i, i+1)
            if j_junc_start is None and wp_n.is_junction:
                j_junc_start = i + 1
                # 교차로 "진입 직전"의 진행각(가급적 j_junc_start-1)
                yaw_before = self.route[max(cur_idx, j_junc_start-1)][0].transform.rotation.yaw
                break
            i += 1

        if j_junc_start is None:
            return None, float('inf')  # 스캔 거리 안에 교차로 없음

        # 2) 교차로 종료(빠져나온 지점) 찾기
        j = j_junc_start
        while j < seg_end_idx and j < len(self.route) and total_d <= max_scan_m:
            if not self.route[j][0].is_junction:
                j_exit = j
                break
            if j < len(self.route) - 1:
                total_d += seg_len(j, j+1)
            j += 1
        else:
            return None, float('inf')  # 교차로를 빠져나오기 전에 스캔 한계 도달

        # 3) 교차로 전후 방향벡터 평균으로 안정적인 좌/우 판정
        # 교차로 진입 직전 구간의 평균 방향벡터 (노이즈 제거)
        before_start = max(cur_idx, j_junc_start - 3)
        before_end = j_junc_start
        f_before_x, f_before_y = 0.0, 0.0
        count_before = 0
        for k in range(before_start, min(before_end, len(self.route) - 1)):
            yaw = self.route[k][0].transform.rotation.yaw
            f_before_x += math.cos(math.radians(yaw))
            f_before_y += math.sin(math.radians(yaw))
            count_before += 1
        if count_before > 0:
            f_before_x /= count_before
            f_before_y /= count_before

        # 교차로 빠져나간 후 구간의 평균 방향벡터 (노이즈 제거)
        after_start = j_exit
        after_end = min(j_exit + 3, len(self.route))
        f_after_x, f_after_y = 0.0, 0.0
        count_after = 0
        for k in range(after_start, after_end):
            yaw = self.route[k][0].transform.rotation.yaw
            f_after_x += math.cos(math.radians(yaw))
            f_after_y += math.sin(math.radians(yaw))
            count_after += 1
        if count_after > 0:
            f_after_x /= count_after
            f_after_y /= count_after

        # 4) 방향벡터 외적으로 좌/우/슬라이트 분류
        cross = f_before_x * f_after_y - f_before_y * f_after_x  # 외적의 z성분
        dot = f_before_x * f_after_x + f_before_y * f_after_y    # 내적
        angle_rad = math.atan2(cross, dot)
        angle_deg = math.degrees(angle_rad)

        a = abs(angle_deg)
        if a >= 60:                   # 큰 굽힘 → Turn
            text = "Turn Left" if angle_deg > 0 else "Turn Right"
        elif 20 <= a < 60:            # 작은 굽힘 → Slight
            text = "Slight Left" if angle_deg > 0 else "Slight Right"
        else:
            text = "Go Straight"      # 거의 직진

        # 현재 위치 ~ 교차로 시작까지의 거리(total_d에서 교차로 시작까지 다시 계산)
        # total_d는 j_junc_start까지의 누적이 아닐 수 있으니, 정확히 다시 계산
        dist_to_junc = 0.0
        for k in range(cur_idx, min(j_junc_start, len(self.route)-1)):
            a = self.route[k][0].transform.location
            b = self.route[k+1][0].transform.location
            dist_to_junc += a.distance(b)

        return text, dist_to_junc

    def _distance_along_route_old(self, location, start_idx, end_idx):
        """경로를 따라 특정 구간의 거리 계산"""
        try:
            if end_idx >= len(self.route_points) or start_idx >= len(self.route_points):
                return float('inf')

            total_distance = 0.0
            for i in range(start_idx, min(end_idx, len(self.route_points) - 1)):
                p1 = self.route_points[i]
                p2 = self.route_points[i + 1]
                total_distance += p1.distance(p2)

            return total_distance
        except Exception:
            return float('inf')

    def spawn_ai_vehicles(self):
        """AI 차량들을 스폰하고 관리"""
        if not hasattr(self, 'ai_vehicles_spawned'):
            self.ai_vehicles_spawned = False
            self.ai_vehicles = []

        # 한 번만 스폰
        if not self.ai_vehicles_spawned:
            try:
                # [변경] 정체 기준 좌표 근처 반경 R 안에서만 스폰
                jam_origin = carla.Location(x=-270.4, y=16.1, z=0.5)   # 고정 좌표
                R = float(os.getenv("AI_SPAWN_RADIUS", "120"))         # 반경(m) — 필요시 조절
                R2 = R * R
                all_sps = self.world.get_map().get_spawn_points()
                def in_radius(sp):
                    dx = sp.location.x - jam_origin.x
                    dy = sp.location.y - jam_origin.y
                    return (dx*dx + dy*dy) <= R2
                spawn_points = [sp for sp in all_sps if in_radius(sp)]

                # 반경 안 포인트가 1개보다 적으면 자동으로 반경을 넓혀 확보(최대 400m)
                if len(spawn_points) < 1:
                    r = R
                    while len(spawn_points) < 1 and r < 400:
                        r += 20
                        r2 = r*r
                        spawn_points = [sp for sp in all_sps
                                        if (sp.location.x - jam_origin.x)**2 + (sp.location.y - jam_origin.y)**2 <= r2]

                random.shuffle(spawn_points)
                vehicles_to_spawn = min(1, len(spawn_points))         # 초기 1대로 고정

                # 4바퀴 이상만 선택(자전거/오토바이 제외)
                all_bps = self.world.get_blueprint_library().filter('vehicle.*')
                blueprints = [bp for bp in all_bps
                              if bp.has_attribute('number_of_wheels')
                              and int(bp.get_attribute('number_of_wheels').as_int()) >= 4]

                for i in range(vehicles_to_spawn):
                    bp = random.choice(blueprints)
                    if bp.has_attribute('role_name'):
                        bp.set_attribute('role_name', 'autopilot')
                    vehicle = self.world.try_spawn_actor(bp, spawn_points[i])

                    if not vehicle:
                        continue
                    vehicle.set_autopilot(True, self.tm_port)
                    # 개별 차량 설정으로 부드러운 주행 보장
                    self.tm.distance_to_leading_vehicle(vehicle, 8.0)  # per-vehicle 보강
                    self.tm.ignore_lights_percentage(vehicle, 0)       # 신호 무시 금지(기본값이지만 명시)

                    # 국도 기본 40km/h (ENV로 바꾸고 싶으면 AI_CRUISE_KMH 사용)
                    target = float(os.getenv("AI_CRUISE_KMH", "40"))
                    p = self._percent_for_target(vehicle, target_kmh=target, respect_limits=True)
                    self.tm.vehicle_percentage_speed_difference(vehicle, p)
                    self._baseline_speed_p[vehicle.id] = p
                    self._last_limit_kmh[vehicle.id] = vehicle.get_speed_limit() or 50.0

                    self.ai_vehicles.append(vehicle)

                self.ai_vehicles_spawned = True
                print(f"🚗 총 {len(self.ai_vehicles)}대의 AI 차량이 스폰되었습니다. (jam_origin={jam_origin}, radius={R}m)")

            except Exception as e:
                print(f"AI 차량 스폰 중 오류: {e}")

    def spawn_specific_vehicles(self):
        """특정 위치에 특정 차량들을 스폰"""
        if not hasattr(self, 'specific_vehicles_spawned'):
            self.specific_vehicles_spawned = False
            self.specific_vehicles = []

        # 한 번만 스폰
        if not self.specific_vehicles_spawned:
            try:
                # 1. 빠른 스포츠카 (플레이어 앞에서 지나감)
                sports_car_bp = self.world.get_blueprint_library().find('vehicle.tesla.model3')
                if sports_car_bp.has_attribute('color'):
                    sports_car_bp.set_attribute('color', '255,0,0')  # 빨간색

                sports_car_location = carla.Location(x=280.0, y=-180.0, z=0.5)
                sports_car_transform = carla.Transform(sports_car_location, carla.Rotation(yaw=90))
                sports_car = self.world.try_spawn_actor(sports_car_bp, sports_car_transform)

                if sports_car:
                    sports_car.set_autopilot(True, self.tm_port)
                    # 스포츠카는 빠르게 주행
                    try:
                        self.tm.vehicle_percentage_speed_difference(sports_car, 20.0)  # 속도 제한의 120%
                    except Exception as e:
                        print(f"스포츠카 Traffic Manager 설정 실패: {e}")
                    self.specific_vehicles.append(sports_car)
                    print(f"🏎️ 스포츠카 스폰: {sports_car_location}")

                # 2. 느린 트럭 (플레이어 뒤에서 따라옴)
                truck_bp = self.world.get_blueprint_library().find('vehicle.carlamotors.carlacola')
                if truck_bp.has_attribute('color'):
                    truck_bp.set_attribute('color', '0,0,255')  # 파란색

                truck_location = carla.Location(x=280.0, y=-250.0, z=0.5)
                truck_transform = carla.Transform(truck_location, carla.Rotation(yaw=90))
                truck = self.world.try_spawn_actor(truck_bp, truck_transform)

                if truck:
                    truck.set_autopilot(True, self.tm_port)
                    # 트럭은 천천히 주행
                    try:
                        self.tm.vehicle_percentage_speed_difference(truck, +30.0)  # 속도 제한의 70%로 감속
                    except Exception as e:
                        print(f"트럭 Traffic Manager 설정 실패: {e}")
                    self.specific_vehicles.append(truck)
                    print(f"🚛 트럭 스폰: {truck_location}")

                # 오토바이는 제외 (안정성 목적)
                pass

                self.specific_vehicles_spawned = True
                print(f"🎯 총 {len(self.specific_vehicles)}대의 특정 차량이 스폰되었습니다.")

            except Exception as e:
                print(f"특정 차량 스폰 중 오류: {e}")

    def ensure_jam_origin(self):
        """한 번만 신호등 기준점을 잡아 self.jam_origin에 저장"""
        if self.jam_origin:
            return
        # 고정 좌표로 단일화 (정체 로직이 참조하는 중심 기준)
        self.jam_origin = carla.Location(x=-270.4, y=16.1, z=0.5)
        print("[JAM] origin set at", self.jam_origin)

    def spawn_jam_core(self, jam_size=10, spacing=7.0):
        """신호등 앞쪽에 10대 정도 핵심 정체 차량을 멀티레인으로 세움"""
        self.ensure_jam_origin()
        w  = self.world
        tm = self.tm
        m  = w.get_map()

        wp0 = m.get_waypoint(self.jam_origin, project_to_road=True, lane_type=carla.LaneType.Driving)
        if not wp0:
            print("[JAM] invalid origin")
            return 0

        # 동일 진행방향 이웃 차선 포함
        lanes = [wp0]
        for adj in (wp0.get_left_lane(), wp0.get_right_lane()):
            if adj and adj.lane_type == carla.LaneType.Driving and (adj.lane_id > 0) == (wp0.lane_id > 0):
                lanes.append(adj)

        # 승용 위주 블루프린트
        bps = [bp for bp in w.get_blueprint_library().filter('vehicle.*')
               if (bp.has_attribute('number_of_wheels') and int(bp.get_attribute('number_of_wheels').as_int()) >= 4)]
        for bp in bps:
            if bp.has_attribute('role_name'):
                bp.set_attribute('role_name', 'autopilot')

        spawned, idx, attempts = 0, 0, 0
        max_attempts = jam_size * 30
        while spawned < jam_size and attempts < max_attempts:
            lane = lanes[idx % len(lanes)]
            step = idx // len(lanes) + 1
            nxt  = lane.next(spacing * step)
            attempts += 1
            idx += 1
            if not nxt:
                continue
            tr = nxt[0].transform
            tr.location.z += 0.5
            bp = random.choice(bps)
            v  = w.try_spawn_actor(bp, tr)
            if not v:
                continue
            v.set_autopilot(True, 8000)

            # 핵 차량은 느리게(정체 유지하되 너무 느리지 않게)
            tm.vehicle_percentage_speed_difference(v, +50.0)  # 제한속도의 50%로 완화
            tm.auto_lane_change(v, False)
            self.jam_vehicles.add(v.id)
            if hasattr(self, 'ai_vehicles'):
                self.ai_vehicles.append(v)
            spawned += 1

        print(f"[JAM] core spawned {spawned}/{jam_size}")
        return spawned

    def _percent_for_target(self, vehicle, target_kmh=40.0, respect_limits=True):
        """TM 퍼센티지 계산: 음수=빠르게, 양수=느리게"""
        limit = vehicle.get_speed_limit() or 50.0
        eff = min(target_kmh, limit) if respect_limits else target_kmh
        p = 100.0 * (1.0 - (eff / max(1.0, limit)))  # +p 느리게, -p 빠르게
        return max(-99.0, min(99.0, p))

    def _maybe_update_speed_for_limit_change(self, v, target_kmh=40.0):
        """제한속도 변화 감지 시에만 속도 업데이트"""
        if not v.is_alive:
            return
        # TM이 초기화되지 않았으면 건너뛰기
        if not hasattr(self, 'tm'):
            return
        cur_limit = v.get_speed_limit() or 50.0
        last = self._last_limit_kmh.get(v.id, cur_limit)
        # 제한이 5km/h 이상 달라졌을 때만 재설정
        if abs(cur_limit - last) >= 5.0:
            target = float(os.getenv("AI_CRUISE_KMH", "40"))
            p = self._percent_for_target(v, target_kmh=target, respect_limits=True)
            self.tm.vehicle_percentage_speed_difference(v, p)
            self._baseline_speed_p[v.id] = p
            self._last_limit_kmh[v.id]   = cur_limit

    def spawn_fixed_ai_vehicles(self):
        """🚀 성능 최적화: 정확히 2대만 스폰 (테슬라 구역 제외)"""
        if getattr(self, 'fixed_npcs_spawned', False):
            return
        self.fixed_npcs_spawned = True
        if not hasattr(self, 'ai_vehicles'):
            self.ai_vehicles = []

        m = self.world.get_map()
        bp_lib = self.world.get_blueprint_library()
        car_bps = [bp for bp in bp_lib.filter('vehicle.*')
                   if bp.has_attribute('number_of_wheels')
                   and int(bp.get_attribute('number_of_wheels').as_int()) >= 4]

        spawned = 0
        for loc in self.fixed_spawn_points[:2]:
            # 차선 정렬(차선 각도/진행방향 맞춤)
            wp = m.get_waypoint(loc, project_to_road=True, lane_type=carla.LaneType.Driving)
            if not wp:
                continue
            tr = wp.transform
            tr.location.z += 0.5

            # 겹치면 앞으로 조금씩 밀면서 자리 찾기
            v = None
            try_cnt = 0
            while try_cnt < 8 and v is None:
                bp = random.choice(car_bps)
                if bp.has_attribute('role_name'):
                    bp.set_attribute('role_name', 'autopilot')
                v = self.world.try_spawn_actor(bp, tr)
                if v:  # 성공
                    break
                nxt = wp.next(6.0)
                if not nxt:
                    break
                wp = nxt[0]
                tr = wp.transform
                tr.location.z += 0.5
                try_cnt += 1

            if not v:
                continue

            # TM 제어 연결 + 국도 40km/h로 맞춤
            v.set_autopilot(True, self.tm_port)
            self.tm.distance_to_leading_vehicle(v, 8.0)
            self.tm.ignore_lights_percentage(v, 0)
            target = float(os.getenv("AI_CRUISE_KMH", "40"))
            p = self._percent_for_target(v, target_kmh=target, respect_limits=True)
            self.tm.vehicle_percentage_speed_difference(v, p)
            self._baseline_speed_p[v.id] = p
            self._last_limit_kmh[v.id] = v.get_speed_limit() or 50.0

            self.ai_vehicles.append(v)
            spawned += 1

        print(f"🚗 고정 좌표 스폰 완료: {spawned}/2 (성능 최적화)")

    def update_bottleneck_zone(self, period=0.5, cruise_kmh=80.0, slow_kmh=25.0, crawl_kmh=5.0):
        """jam_origin을 중심으로 r_out/r_in 링을 만들어 감속/정지를 유도 (히스테리시스 적용)"""
        now = time.time()
        if (now - self._last_zone_update) < period or not self.jam_origin:
            return
        self._last_zone_update = now

        # TM이 초기화되지 않았으면 건너뛰기
        if not hasattr(self, 'tm'):
            return
        tm = self.tm
        cx, cy = self.jam_origin.x, self.jam_origin.y

        # 히스테리시스 적용된 반경들
        r_in, r_out = self.jam_zone["r_in"], self.jam_zone["r_out"]
        h_in, h_out = self.jam_zone["hys_in"], self.jam_zone["hys_out"]
        r_in_enter2  = (r_in)**2
        r_in_exit2   = (r_in + h_in)**2
        r_out_enter2 = (r_out)**2
        r_out_exit2  = (r_out + h_out)**2

        HOLD = 1.0  # 최소 유지시간(초)

        # 업데이트 대상: 우리가 관리하는 ai_vehicles만 (성능)
        candidates = list(getattr(self, 'ai_vehicles', []))

        for v in candidates:
            if not v.is_alive:
                continue
            loc = v.get_location()
            d2  = (loc.x - cx)**2 + (loc.y - cy)**2

            # 핵 차량은 그대로 유지
            if v.id in self.jam_vehicles:
                desired_state = 2
            else:
                prev = self._zone_state.get(v.id, 0)
                # 히스테리시스 적용한 상태 전이
                if prev == 2:
                    desired_state = 1 if d2 > r_in_exit2 and d2 <= r_out_exit2 else (0 if d2 > r_out_exit2 else 2)
                elif prev == 1:
                    if d2 <= r_in_enter2: desired_state = 2
                    elif d2 > r_out_exit2: desired_state = 0
                    else: desired_state = 1
                else:  # prev == 0
                    desired_state = 1 if d2 <= r_out_enter2 else 0

            # 충분히 유지했는지 체크
            last_t = self._zone_last_change.get(v.id, 0.0)
            if desired_state != self._zone_state.get(v.id, 0) and (now - last_t) < HOLD:
                continue  # 너무 잦은 변경 방지

            # 원하는 퍼센트 계산
            if desired_state == 2:
                p = self._percent_for_target(v, crawl_kmh)  # 크리핑
                lane_change = False
            elif desired_state == 1:
                p = self._percent_for_target(v, slow_kmh)   # 감속
                lane_change = False
            else:
                # 밖: 순항 복구
                if v.id not in self._baseline_speed_p:
                    self._baseline_speed_p[v.id] = self._percent_for_target(v, cruise_kmh)
                p = self._baseline_speed_p[v.id]
                lane_change = True

            # 값이 실제로 바뀔 때만 TM에 전달
            if abs(self._last_p.get(v.id, 999) - p) > 0.5:
                prev_state = self._zone_state.get(v.id, 0)
                tm.vehicle_percentage_speed_difference(v, p)
                tm.auto_lane_change(v, lane_change)
                self._last_p[v.id] = p
                self._zone_state[v.id] = desired_state
                self._zone_last_change[v.id] = now

                # 존 탈출 시 원복
                if prev_state in (1, 2) and desired_state == 0:
                    # 존 탈출: 최신 제한속도 기준으로 baseline 갱신 후 적용
                    target = float(os.getenv("AI_CRUISE_KMH", "40"))
                    p = self._percent_for_target(v, target_kmh=target, respect_limits=True)
                    tm.vehicle_percentage_speed_difference(v, p)
                    tm.auto_lane_change(v, True)
                    self._baseline_speed_p[v.id] = p
                    self._last_limit_kmh[v.id] = v.get_speed_limit() or 50.0



# ==============================================================================
# -- DualControl -----------------------------------------------------------
# ==============================================================================


class DualControl(object):
    def __init__(self, world, start_in_autopilot):
        # Keep a reference to world for speed feedback (coast controller)
        self._world = world
        self._autopilot_enabled = start_in_autopilot
        if isinstance(world.player, carla.Vehicle):
            self._control = carla.VehicleControl()
            world.player.set_autopilot(self._autopilot_enabled)
            # ▶ 시작부터 Drive 모드 보장
            self._control.manual_gear_shift = False   # 자동 변속 유지(기어 필드는 로직 게이트용)
            self._control.gear = 1
            self._control.reverse = False
        elif isinstance(world.player, carla.Walker):
            self._control = carla.WalkerControl()
            self._autopilot_enabled = False
            self._rotation = world.player.get_transform().rotation
        else:
            raise NotImplementedError("Actor type not supported")
        self._steer_cache = 0.0
        world.hud.notification("Press 'H' or '?' for help.", seconds=4.0)

        # initialize steering wheel
        pygame.joystick.init()

        joystick_count = pygame.joystick.get_count()
        if joystick_count > 1:
            raise ValueError("Please Connect Just One Joystick")

        self._joystick = pygame.joystick.Joystick(0)
        self._joystick.init()

        self._parser = ConfigParser()
        self._parser.read('wheel_config.ini')
        self._steer_idx = int(
            self._parser.get('G29 Racing Wheel', 'steering_wheel'))
        self._throttle_idx = int(
            self._parser.get('G29 Racing Wheel', 'throttle'))
        self._brake_idx = int(self._parser.get('G29 Racing Wheel', 'brake'))
        self._reverse_idx = int(self._parser.get('G29 Racing Wheel', 'reverse'))
        self._handbrake_idx = int(
            self._parser.get('G29 Racing Wheel', 'handbrake'))

        self._left_blinker_on = False
        self._right_blinker_on = False
        self._left_button_prev = False
        self._right_button_prev = False

        # 와이퍼 상태 초기화
        self._wiper_level = 0  # 0: OFF, 1: LOW, 2: MEDIUM, 3: HIGH
        self._l3_button_prev = False
        # ○(Circle) / Camera-toggle 버튼 인덱스(환경에 따라 다를 수 있어 둘 다 허용)
        self._btn_circle = 1
        self._btn_camera_toggle = 2

        # ── 페달 데드존(노이즈 무시)
        self._throttle_deadzone = 0.02
        self._brake_deadzone    = 0.08   # G29 캘리브가 약간 올라오는 경우 대비

        # --- Coast/Hold (quasi-cruise) state ---
        self._prev_throttle_raw = 0.0
        self._coast_hold_active = False
        self._coast_target_kph = 0.0
        self._coast_until_wall = 0.0
        # Tunables
        self._coast_min_throttle = 0.15
        self._coast_kp = 0.05
        self._coast_max_throttle = 0.40
        self._coast_hold_seconds = 50.0

        # --- Creep (idle crawl like real AT car) ---
        self._creep_enabled = True
        self._creep_target_kph = 8.0       # ← 원하면 4~10으로 조절
        self._creep_min_throttle = 0.08    # ↑ 정지 마찰/구름저항을 확실히 극복
        self._creep_kp = 0.05              # ↑ 목표보다 느리면 더 민첩하게 받쳐줌
        self._creep_max_throttle = 0.30
        self._creep_deadband_kph = 0.05
        # 정지 탈출 킥(anti-stiction): 완전 정지 근처에서 잠깐 힘줘 출발
        self._creep_kick_throttle = 0.18   # 18% 이상 주입
        self._creep_kick_kph = 0.5         # 0.5 km/h 미만일 때 킥


    def parse_events(self, world, clock):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return True
            elif event.type == pygame.JOYBUTTONDOWN:
                # === 연습 모드에서 R3 버튼(10번)으로 스킵 ===
                if getattr(world, 'practice_mode', False) and event.button == 10:  # R3 버튼
                    print("⏭️ 연습 모드 스킵 (R3)! 카운트다운으로 진행...")
                    world.practice_mode = False
                    world.await_start = True
                    world.hud.notification("⏭️ Practice skipped!", seconds=1.5)
                    time.sleep(0.3)
                    # 카운트다운 초기화 (처음부터 시작)
                    world._start_count = 3
                    world._start_next_wall = time.time() + 1.0
                    world.hud.show_center_overlay("Scenario will start.\n3", dim_alpha=180)
                    continue

                # === 연습 모드 중에는 Circle/Camera 버튼 무시 ===
                if getattr(world, 'practice_mode', False):
                    # 연습 모드 중에는 R3 외의 버튼 무시
                    continue

                # === 시작/종료 대기 상태에서의 O(○)/카메라 토글 처리 (연습 모드가 아닐 때만) ===
                if getattr(world, 'await_start', False) and event.button in (self._btn_circle, self._btn_camera_toggle):
                    world.start_scenario()
                    # 버튼 2로 시작했으면 카메라도 즉시 한 번 토글
                    if event.button == self._btn_camera_toggle:
                        try:
                            world.camera_manager.toggle_camera()
                        except Exception as e:
                            print(f"[WARN] Camera toggle on start failed: {e}")
                    continue
                if getattr(world, 'await_exit', False) and event.button in (self._btn_circle, self._btn_camera_toggle):
                    world.request_quit = True
                    continue
                if event.button == 0:
                    world.restart()
                elif event.button == 1:
                    # 시작/종료 대기 중에는 토글 동작 억제
                    if not (getattr(world, 'await_start', False) or getattr(world, 'await_exit', False)):
                        world.hud.toggle_info()
                elif event.button == 2:
                    if not (getattr(world, 'await_start', False) or getattr(world, 'await_exit', False)):
                        world.camera_manager.toggle_camera()
                elif event.button == 3:
                    world.next_weather()
                elif event.button == self._reverse_idx:
                    self._control.gear = 1 if self._control.reverse else -1
                elif event.button == 23:
                    world.camera_manager.next_sensor()

            elif event.type == pygame.KEYUP:
                if self._is_quit_shortcut(event.key):
                    return True
                elif event.key == K_BACKSPACE:
                    world.restart()
                elif event.key == K_F1:
                    world.hud.toggle_info()
                elif event.key == K_h or (event.key == K_SLASH and pygame.key.get_mods() & KMOD_SHIFT):
                    world.hud.help.toggle()
                elif event.key == K_TAB:
                    world.camera_manager.toggle_camera()
                elif event.key == K_c and pygame.key.get_mods() & KMOD_SHIFT:
                    world.next_weather(reverse=True)
                elif event.key == K_c:
                    world.next_weather()
                elif event.key == K_BACKQUOTE:
                    world.camera_manager.next_sensor()

                # 키보드로 시작/종료 허용 (연습 모드가 아닐 때만)
                if getattr(world, 'await_start', False) and not getattr(world, 'practice_mode', False) and event.key in (K_RETURN, K_SPACE, K_o, K_2):
                    world.start_scenario()
                    return False

                if getattr(world, 'await_exit', False) and event.key in (K_RETURN, K_SPACE, K_o, K_2):
                    world.request_quit = True
                    return False

                elif event.key > K_0 and event.key <= K_9:
                    world.camera_manager.set_sensor(event.key - 1 - K_0)
                elif event.key == K_r:
                    world.camera_manager.toggle_recording()
                if isinstance(self._control, carla.VehicleControl):
                    if event.key == K_q:
                        self._control.gear = 1 if self._control.reverse else -1
                    elif event.key == K_m:
                        # 와이퍼 토글 (Sub3와 동일)
                        if not hasattr(self, '_wiper_level'):
                            self._wiper_level = 0
                        self._wiper_level = 1 if self._wiper_level == 0 else 0
                        world.hud.notification('Wiper: %s' % ('ON' if self._wiper_level else 'OFF'), seconds=2.0)
                        # 연습 모드: 와이퍼 완료 표시
                        if getattr(world, 'practice_mode', False):
                            world._practice_wiper_done = True
                    elif event.key == K_j:
                        # 좌측 깜빡이 토글 (Sub4와 동일)
                        try:
                            current_lights = world.player.get_light_state()
                            if current_lights & carla.VehicleLightState.LeftBlinker:
                                # 좌측 깜빡이가 켜져있으면 끄기
                                new_lights = current_lights & ~carla.VehicleLightState.LeftBlinker
                                world.indicator_status = "OFF"
                                world.hud.notification('Left Blinker: OFF', seconds=2.0)
                            else:
                                # 좌측 깜빡이 켜기
                                new_lights = current_lights | carla.VehicleLightState.LeftBlinker
                                world.indicator_status = "LEFT"
                                world.hud.notification('Left Blinker: ON', seconds=2.0)
                                # 연습 모드: 좌측 깜빡이 완료 표시 (현재 단계가 좌측 깜빡이일 때만)
                                if getattr(world, 'practice_mode', False):
                                    if world.practice_step == 1:  # 1: Left Blinker
                                        world._practice_left_blinker_done = True
                                        print("✅ 연습: 좌측 깜빡이 완료")
                            # CARLA 올바른 방식으로 설정
                            world.player.set_light_state(carla.VehicleLightState(new_lights))
                        except Exception as e:
                            print(f"좌측 깜빡이 설정 실패: {e}")
                    elif event.key == K_l:
                        # 우측 깜빡이 토글 (Sub4와 동일)
                        try:
                            current_lights = world.player.get_light_state()
                            if current_lights & carla.VehicleLightState.RightBlinker:
                                # 우측 깜빡이가 켜져있으면 끄기
                                new_lights = current_lights & ~carla.VehicleLightState.RightBlinker
                                world.indicator_status = "OFF"
                                world.hud.notification('Right Blinker: OFF', seconds=2.0)
                            else:
                                # 우측 깜빡이 켜기
                                new_lights = current_lights | carla.VehicleLightState.RightBlinker
                                world.indicator_status = "RIGHT"
                                world.hud.notification('Right Blinker: ON', seconds=2.0)
                                # 연습 모드: 우측 깜빡이 완료 표시 (현재 단계가 우측 깜빡이일 때만)
                                if getattr(world, 'practice_mode', False):
                                    if world.practice_step == 2:  # 2: Right Blinker
                                        world._practice_right_blinker_done = True
                                        print("✅ 연습: 우측 깜빡이 완료")
                            # CARLA 올바른 방식으로 설정
                            world.player.set_light_state(carla.VehicleLightState(new_lights))
                        except Exception as e:
                            print(f"우측 깜빡이 설정 실패: {e}")
                    elif self._control.manual_gear_shift and event.key == K_COMMA:
                        self._control.gear = max(-1, self._control.gear - 1)
                    elif self._control.manual_gear_shift and event.key == K_PERIOD:
                        self._control.gear = self._control.gear + 1
                    elif event.key == K_p:
                        self._autopilot_enabled = not self._autopilot_enabled
                        world.player.set_autopilot(self._autopilot_enabled)
                        world.hud.notification('Autopilot %s' % ('On' if self._autopilot_enabled else 'Off'))
        # 🎮 여기서부터는 매 프레임마다 버튼 상태 체크 (깜빡이 토글용)
        jsButtons = [float(self._joystick.get_button(i)) for i in range(self._joystick.get_numbuttons())]

        # 🔺 왼쪽 깜빡이: 버튼 5
        if jsButtons[5]:
            if not hasattr(self, '_left_button_prev') or not self._left_button_prev:
                self._left_blinker_on = not getattr(self, '_left_blinker_on', False)
                self._right_blinker_on = False
                if self._left_blinker_on:
                    world.player.set_light_state(carla.VehicleLightState.LeftBlinker)
                    # 연습 모드: 좌측 깜빡이 완료 표시 (현재 단계가 좌측 깜빡이일 때만)
                    if getattr(world, 'practice_mode', False):
                        if world.practice_step == 1:  # 1: Left Blinker
                            world._practice_left_blinker_done = True
                            print("✅ 연습: 좌측 깜빡이 완료")
                else:
                    world.player.set_light_state(carla.VehicleLightState.NONE)
            self._left_button_prev = True
        else:
            self._left_button_prev = False

        # 🔺 오른쪽 깜빡이: 버튼 4
        if jsButtons[4]:
            if not hasattr(self, '_right_button_prev') or not self._right_button_prev:
                self._right_blinker_on = not getattr(self, '_right_blinker_on', False)
                self._left_blinker_on = False
                if self._right_blinker_on:
                    world.player.set_light_state(carla.VehicleLightState.RightBlinker)
                    # 연습 모드: 우측 깜빡이 완료 표시 (현재 단계가 우측 깜빡이일 때만)
                    if getattr(world, 'practice_mode', False):
                        if world.practice_step == 2:  # 2: Right Blinker
                            world._practice_right_blinker_done = True
                            print("✅ 연습: 우측 깜빡이 완료")
                else:
                    world.player.set_light_state(carla.VehicleLightState.NONE)
            self._right_button_prev = True
        else:
            self._right_button_prev = False

        # 🔄 와이퍼 제어: L3 버튼 (11번)
        if jsButtons[11]:  # L3 버튼
            if not self._l3_button_prev:  # 한 번 눌렀을 때만 토글
                self._wiper_level = 0 if self._wiper_level == 1 else 1  # 0↔1 토글

                # 와이퍼 단계에 따른 메시지 출력
                wiper_messages = {
                    0: "Wiper: OFF",
                    1: "Wiper: ON"
                }

                message = wiper_messages[self._wiper_level]
                world.hud.notification(message, seconds=2.0)
                print(f"🔄 {message}")

                # 연습 모드: 와이퍼 완료 표시 (현재 단계가 와이퍼일 때만)
                if getattr(world, 'practice_mode', False):
                    if world.practice_step == 0:  # 0: Wiper
                        world._practice_wiper_done = True
                        print("✅ 연습: 와이퍼 완료")

            self._l3_button_prev = True
        else:
            self._l3_button_prev = False

        if not self._autopilot_enabled:
            if isinstance(self._control, carla.VehicleControl):
                self._parse_vehicle_keys(pygame.key.get_pressed(), clock.get_time())
                self._parse_vehicle_wheel()
                self._control.reverse = self._control.gear < 0
            elif isinstance(self._control, carla.WalkerControl):
                self._parse_walker_keys(pygame.key.get_pressed(), clock.get_time())
            world.player.apply_control(self._control)

        # === 자율주행 R2 버튼 제어 ===
        jsButtons = [float(self._joystick.get_button(i)) for i in range(self._joystick.get_numbuttons())]

        if not hasattr(self, '_r2_was_pressed'):
            self._r2_was_pressed = False

        if jsButtons[6]:  # R2 눌렸을 때
            if not self._r2_was_pressed:  # 한 번 눌렀을 때만 토글
                self._autopilot_enabled = not self._autopilot_enabled
                world.player.set_autopilot(self._autopilot_enabled)
                msg = "Autopilot ON" if self._autopilot_enabled else "Autopilot OFF"
                world.hud.notification(msg)
            self._r2_was_pressed = True
        else:
            self._r2_was_pressed = False

    def _parse_vehicle_keys(self, keys, milliseconds):
        throttle_pressed = keys[K_UP] or keys[K_w]
        brake_pressed = keys[K_DOWN] or keys[K_s]

        self._control.throttle = 1.0 if throttle_pressed else 0.0
        steer_increment = 5e-4 * milliseconds
        if keys[K_LEFT] or keys[K_a]:
            self._steer_cache -= steer_increment
        elif keys[K_RIGHT] or keys[K_d]:
            self._steer_cache += steer_increment
        else:
            self._steer_cache = 0.0
        self._steer_cache = min(0.7, max(-0.7, self._steer_cache))
        self._control.steer = round(self._steer_cache, 1)
        self._control.brake = 1.0 if brake_pressed else 0.0
        self._control.hand_brake = keys[K_SPACE]

        # 연습 모드: 가속/브레이크 입력 감지 (현재 단계일 때만)
        if getattr(self, '_world', None) and getattr(self._world, 'practice_mode', False):
            if throttle_pressed and self._world.practice_step == 3:  # 3: Accelerator
                if not getattr(self._world, '_practice_accel_done', False):
                    self._world._practice_accel_done = True
                    print("✅ 연습: 가속 페달 완료")
            if brake_pressed and self._world.practice_step == 4:  # 4: Brake
                if not getattr(self._world, '_practice_brake_done', False):
                    self._world._practice_brake_done = True
                    print("✅ 연습: 브레이크 완료")

    def _parse_vehicle_wheel(self):
        numAxes = self._joystick.get_numaxes()
        jsInputs = [float(self._joystick.get_axis(i)) for i in range(numAxes)]
        jsButtons = [float(self._joystick.get_button(i)) for i in range(self._joystick.get_numbuttons())]

        # Sub3 방식: 로그 함수 사용 (더 세밀한 제어)
        K1 = 0.5
        steerCmd = K1 * jsInputs[self._steer_idx]

        K2 = 1.4
        throttleCmd = K2 + (2.05 * math.log10(
            -0.7 * jsInputs[self._throttle_idx] + 1.4) - 1.2) / 0.92
        if throttleCmd <= 0:
            throttleCmd = 0
        elif throttleCmd > 1:
            throttleCmd = 1

        brakeCmd = 1.1 + (2.05 * math.log10(  # 1.6 → 1.1 (브레이크 효과 적절히 감소)
            -0.7 * jsInputs[self._brake_idx] + 1.4) - 1.2) / 0.92
        if brakeCmd <= 0:
            brakeCmd = 0
        elif brakeCmd > 1:
            brakeCmd = 1

        # 기어 변속: 위쪽(14) → Drive / 아래쪽(15) → Reverse
        if len(jsButtons) > 14 and jsButtons[14]:
            self._control.gear = 1
            self._control.reverse = False
        elif len(jsButtons) > 15 and jsButtons[15]:
            self._control.gear = -1
            self._control.reverse = True

        # ---- Steering applies directly
        self._control.steer = steerCmd

        # ── 페달 데드존 적용
        raw_throttle = throttleCmd
        raw_brake = brakeCmd
        thr_off = (raw_throttle < self._throttle_deadzone)
        brk_off = (raw_brake < self._brake_deadzone)

        # Detect throttle release (pressed -> released)
        just_released = (self._prev_throttle_raw > 0.05 and thr_off)

        now_wall = time.time()
        try:
            v = self._world.player.get_velocity()
            speed_kph = 3.6 * math.sqrt(v.x*v.x + v.y*v.y + v.z*v.z)
            # 전/후 진행 부호가 있는 "전방 속도" (후진 롤백 보정용)
            fwd = self._world.player.get_transform().get_forward_vector()
            spd_signed = (v.x*fwd.x + v.y*fwd.y + v.z*fwd.z)  # m/s (전방 +, 후방 -)
            spd_signed_kph = 3.6 * spd_signed
        except Exception:
            speed_kph = 0.0
            spd_signed_kph = 0.0

        if just_released and brk_off and self._world.scenario_started:
            # Hold current speed (clamped) or at least 20 km/h (creep preference)
            target = max(20.0, min(speed_kph, 60.0))
            self._coast_target_kph = target
            self._coast_hold_active = True
            self._coast_until_wall = now_wall + self._coast_hold_seconds

        # Cancel coast when user intervenes or timer ends
        if (not thr_off) or (not brk_off) or (now_wall > self._coast_until_wall):
            self._coast_hold_active = False

        inj = 0.0
        if self._coast_hold_active and self._world.scenario_started:
            err = self._coast_target_kph - speed_kph  # km/h
            if err > 0.3:  # only add when dropping below target
                inj = self._coast_min_throttle + self._coast_kp * err
                inj = max(0.0, min(self._coast_max_throttle, inj))

        # --- Creep injection (only when no pedal & no brake & gear >= 1) ---
        creep_inj = 0.0
        if (self._creep_enabled
            and thr_off and brk_off
            and not self._control.reverse
            and getattr(self._control, "gear", 0) >= 1
            and self._world.scenario_started):
            # 목표보다 느리거나(정지 포함) 후방으로 밀리면(언덕 롤백) 앞으로 밀어줌
            err_c = self._creep_target_kph - spd_signed_kph  # 전방 기준 오차
            if err_c > self._creep_deadband_kph:
                creep_inj = self._creep_min_throttle + self._creep_kp * err_c
                creep_inj = max(0.0, min(self._creep_max_throttle, creep_inj))
            # 정지 탈출 킥: 아주 느리면 잠깐 크게 밀어 초기 가속 확보
            if speed_kph < self._creep_kick_kph:
                creep_inj = max(creep_inj, self._creep_kick_throttle)

        # Final brake/throttle with both injections
        if not self._world.scenario_started:
            # 시작 전엔 차량을 고정(미세 노이즈 무시 + 살짝 브레이크)
            self._control.brake = max(raw_brake, 0.25)
            self._control.throttle = 0.0
        else:
            self._control.brake = raw_brake
            self._control.throttle = max(raw_throttle, inj, creep_inj)

        # Remember for next frame
        self._prev_throttle_raw = raw_throttle

        # 핸드브레이크 (안전하게 버튼 인덱스 체크)
        if len(jsButtons) > self._handbrake_idx:
            self._control.hand_brake = bool(jsButtons[self._handbrake_idx])
        else:
            self._control.hand_brake = False

        # 연습 모드: 가속/브레이크 페달 입력 감지 (현재 단계일 때만)
        if getattr(self._world, 'practice_mode', False):
            if raw_throttle > 0.3 and self._world.practice_step == 3:  # 3: Accelerator
                if not getattr(self._world, '_practice_accel_done', False):
                    self._world._practice_accel_done = True
                    print("✅ 연습: 가속 페달 완료")
            if raw_brake > 0.3 and self._world.practice_step == 4:  # 4: Brake
                if not getattr(self._world, '_practice_brake_done', False):
                    self._world._practice_brake_done = True
                    print("✅ 연습: 브레이크 완료")


    def _parse_walker_keys(self, keys, milliseconds):
        self._control.speed = 0.0
        if keys[K_DOWN] or keys[K_s]:
            self._control.speed = 0.0
        if keys[K_LEFT] or keys[K_a]:
            self._control.speed = .01
            self._rotation.yaw -= 0.08 * milliseconds
        if keys[K_RIGHT] or keys[K_d]:
            self._control.speed = .01
            self._rotation.yaw += 0.08 * milliseconds
        if keys[K_UP] or keys[K_w]:
            self._control.speed = 5.556 if pygame.key.get_mods() & KMOD_SHIFT else 2.778
        self._control.jump = keys[K_SPACE]
        self._rotation.yaw = round(self._rotation.yaw, 1)
        self._control.direction = self._rotation.get_forward_vector()

    @staticmethod
    def _is_quit_shortcut(key):
        return (key == K_ESCAPE) or (key == K_q and pygame.key.get_mods() & KMOD_CTRL)


# ==============================================================================
# -- HUD -----------------------------------------------------------------------
# ==============================================================================


class HUD(object):
    def __init__(self, width, height):
        self.dim = (width, height)
        font = pygame.font.Font(pygame.font.get_default_font(), 20)
        font_name = 'courier' if os.name == 'nt' else 'mono'
        fonts = [x for x in pygame.font.get_fonts() if font_name in x]
        default_font = 'ubuntumono'
        mono = default_font if default_font in fonts else fonts[0]
        mono = pygame.font.match_font(mono)
        self._font_mono = pygame.font.Font(mono, 12 if os.name == 'nt' else 14)
        self._notifications = FadingText(font, (width, 40), (0, height - 40))
        self.help = HelpText(pygame.font.Font(mono, 24), width, height)
        self.server_fps = 0
        self.frame = 0
        self.simulation_time = 0
        self._show_info = True
        self._info_text = []
        self._server_clock = pygame.time.Clock()
        # ─ Blinker HUD state
        self._blinker_left = False
        self._blinker_right = False
        self._blink_visible = True
        self._last_blink_toggle_ms = 0

        # === Sub4와 동일한 HUD 시스템 ===
        # 하단 상태바
        self._font_status = pygame.font.Font(mono, 22)   # 하단 상태바
        self._status_speed_kph = 0.0
        self._status_speed_limit = 0.0
        self._status_nav = 'Continue'
        self._status_next_text = 'Continue'

        # 중앙 오버레이(시작/종료)
        self._font_center = pygame.font.Font(mono, 56)
        self._center_overlay_active = False
        self._center_text = ""
        self._center_dim_alpha = 160

        # 상단 턴 배너 (Sub2/Sub3 방식)
        self._font_turn = pygame.font.SysFont("verdana", 48, bold=True)
        self._banner_hold_until = 0.0
        self._banner_hold_text = ""

        # === 와이퍼 아이콘 시스템 ===
        self._wiper_icon_active = False
        self._wiper_icon_surface = None
        self._load_wiper_icon()

        # === 와이퍼 깜빡임 효과 (처음 3번) ===
        self._wiper_blink_count = 0       # 깜빡인 횟수
        self._wiper_blink_visible = True  # 현재 표시 여부
        self._wiper_blink_last = 0.0      # 마지막 깜빡임 시간
        self._wiper_prev_level = 0        # 이전 와이퍼 레벨 (0→1 감지용)

    def on_world_tick(self, timestamp):
        self._server_clock.tick()
        self.server_fps = self._server_clock.get_fps()
        self.frame = timestamp.frame

        # 연습 모드 중에는 시간 정지 (simulation_time 업데이트 안함)
        if not hasattr(self, '_practice_freeze_time'):
            self._practice_freeze_time = None

        # 연습 모드 진입 시 시간 고정
        if getattr(self, '_freeze_time', False):
            if self._practice_freeze_time is None:
                self._practice_freeze_time = timestamp.elapsed_seconds
            self.simulation_time = self._practice_freeze_time
        else:
            self.simulation_time = timestamp.elapsed_seconds
            self._practice_freeze_time = None

    def tick(self, world, clock):
        self._notifications.tick(world, clock)
        if not self._show_info:
            return

        # 🚀 성능 최적화: 기본 정보만 수집 (Sub4 방식)
        t = world.player.get_transform()
        v = world.player.get_velocity()
        c = world.player.get_control()

        # ─ Read player's blinker state (깜빡이 아이콘용)
        try:
            ls = world.player.get_light_state()
            self._blinker_left  = bool(ls & carla.VehicleLightState.LeftBlinker)
            self._blinker_right = bool(ls & carla.VehicleLightState.RightBlinker)
        except Exception:
            self._blinker_left = self._blinker_right = False

        # Blink toggle (every 500ms)
        now = pygame.time.get_ticks()
        if now - self._last_blink_toggle_ms > 500:
            self._blink_visible = not self._blink_visible
            self._last_blink_toggle_ms = now

        heading = 'N' if abs(t.rotation.yaw) < 89.5 else ''
        heading += 'S' if abs(t.rotation.yaw) > 90.5 else ''
        heading += 'E' if 179.5 > t.rotation.yaw > 0.5 else ''
        heading += 'W' if -0.5 > t.rotation.yaw > -179.5 else ''

        # Sub4 방식: collision history 계산
        colhist = world.collision_sensor.get_collision_history()
        collision = [colhist[x + self.frame - 200] for x in range(0, 200)]
        max_col = max(1.0, max(collision))
        collision = [x / max_col for x in collision]

        # 🚀 성능 최적화: 차량 목록 가져오기를 10프레임마다만 실행
        if not hasattr(self, '_vehicle_count_cache'):
            self._vehicle_count_cache = 0
            self._vehicle_count_frame = 0
        self._vehicle_count_frame += 1
        if self._vehicle_count_frame % 10 == 0:
            vehicles = world.world.get_actors().filter('vehicle.*')
            self._vehicle_count_cache = len(vehicles)

        self._info_text = [
            'Server:  % 16.0f FPS' % self.server_fps,
            'Client:  % 16.0f FPS' % clock.get_fps(),
            '',
            'Vehicle: % 20s' % get_actor_display_name(world.player, truncate=20),
            'Map:     % 20s' % world.world.get_map().name.split('/')[-1],
            'Simulation time: % 12s' % datetime.timedelta(seconds=int(self.simulation_time)),
            '',
            'Speed:   % 15.0f km/h' % (3.6 * math.sqrt(v.x**2 + v.y**2 + v.z**2)),
            u'Heading:% 16.0f\N{DEGREE SIGN} % 2s' % (t.rotation.yaw, heading),
            'Location:% 20s' % ('(% 5.1f, % 5.1f)' % (t.location.x, t.location.y)),
            'GNSS:% 24s' % ('(% 2.6f, % 3.6f)' % (world.gnss_sensor.lat, world.gnss_sensor.lon)),
            'Height:  % 18.0f m' % t.location.z,
            '']

        if hasattr(world, 'current_route_index') and world.current_route_index < len(world.route):
            # 메시지 기반 안내 표시
            if hasattr(world, 'nav_next_text'):
                self._info_text.append(f'Next: {world.nav_next_text}')
            else:
                self._info_text.append(f'Direction: {world.nav_direction}')
            self._info_text.append(f'Nav: {world.nav_waypoint_info} | Distance: {world.nav_distance:.1f} m')
        elif hasattr(world, 'nav_direction'):
            self._info_text.append(f'Direction: {world.nav_direction}')
            self._info_text.append('Nav: Setting up route...')

        # --- Blinkers (LEFT/RIGHT/HAZARD) 계산 & 토글 애니메이션 (Sub4 방식) ---
        if not hasattr(self, '_blink_last'):
            self._blink_last = time.time()
            self._blink_visible = True
            self._blinker_left = False
            self._blinker_right = False

        try:
            ls = world.player.get_light_state()
        except Exception:
            ls = carla.VehicleLightState.NONE

        self._blinker_left  = bool(ls & carla.VehicleLightState.LeftBlinker)
        self._blinker_right = bool(ls & carla.VehicleLightState.RightBlinker)

        now = time.time()
        if now - self._blink_last > 0.5:  # 필요시 0.35~0.6 조절
            self._blink_visible = not self._blink_visible
            self._blink_last = now

        # Sub4 방식: 깜빡이가 켜져 있을 때만 표시 (OFF는 표시 안함)
        if self._blinker_left and self._blinker_right:
            text = 'Indicator: HAZARD ' + ('◀▶' if self._blink_visible else '  ')
            self._info_text.append(text)
        elif self._blinker_left:
            text = 'Indicator: LEFT  ' + ('◀◀' if self._blink_visible else '  ')
            self._info_text.append(text)
        elif self._blinker_right:
            text = 'Indicator: RIGHT ' + ('▶▶' if self._blink_visible else '  ')
            self._info_text.append(text)

        # === Sub4 방식: 하단 상태바 값 캐싱 ===
        try:
            v = world.player.get_velocity()
            self._status_speed_kph = 3.6 * (v.x*v.x + v.y*v.y + v.z*v.z) ** 0.5
        except Exception:
            self._status_speed_kph = 0.0
        try:
            limit = float(world.player.get_speed_limit())
            # === 제한 속도 30km/h를 60km/h로 변환 (HUD 표시용) ===
            if limit and abs(limit - 30.0) < 1.0:  # 30km/h (±1 오차 허용)
                limit = 60.0
            self._status_speed_limit = limit
        except Exception:
            self._status_speed_limit = 0.0
        self._status_nav = getattr(world, 'nav_direction', 'Continue') or 'Continue'
        self._status_next_text = getattr(world, 'nav_next_text', self._status_nav) or 'Continue'

        if isinstance(c, carla.VehicleControl):
            self._info_text += [
                ('Throttle:', c.throttle, 0.0, 1.0),
                ('Steer:', c.steer, -1.0, 1.0),
                ('Brake:', c.brake, 0.0, 1.0),
                ('Reverse:', c.reverse),
                ('Hand brake:', c.hand_brake),
                ('Manual:', c.manual_gear_shift),
                'Gear:        %s' % {-1: 'R', 0: 'N'}.get(c.gear, c.gear)]
        elif isinstance(c, carla.WalkerControl):
            self._info_text += [
                ('Speed:', c.speed, 0.0, 5.556),
                ('Jump:', c.jump)]
        # Sub4 방식: 차량 수 관련 정보 제거 (깔끔한 HUD)
        self._info_text += ['']


    def toggle_info(self):
        self._show_info = not self._show_info

    def notification(self, text, seconds=2.0):
        self._notifications.set_text(text, seconds=seconds)

    def error(self, text):
        self._notifications.set_text('Error: %s' % text, (255, 0, 0))

    # === 중앙 오버레이 API ===
    def show_center_overlay(self, text, dim_alpha=160):
        self._center_text = text
        self._center_dim_alpha = int(dim_alpha)
        self._center_overlay_active = True

    def hide_center_overlay(self):
        self._center_overlay_active = False

    def render_turn_banner(self, display, world):
        """Sub3 방식: 상단 턴/차선변경 배너 렌더링 (모든 길 안내 표시)"""
        try:
            txt = getattr(world, 'nav_direction', '') or ''
            low = txt.lower()
            now = time.time()

            # Sub3 방식: 길 안내 텍스트 설정 (좌/우가 아니어도 표시)
            is_navigation = ('left' in low) or ('right' in low) or ('lane' in low) or ('change' in low) or ('straight' in low)

            if (('left' in low) or ('right' in low)):
                # 현재 좌/우 기동이면 다음 텍스트를 보존하고 3초 유지
                self._banner_hold_text  = getattr(world, 'nav_next_text', txt)
                self._banner_hold_until = now + 3.0
                line = getattr(world, 'nav_next_text', txt)
            else:
                # 좌/우가 아니어도 길 안내 표시 (Go straight 등)
                if now < getattr(self, '_banner_hold_until', 0):
                    line = getattr(self, '_banner_hold_text', '')
                else:
                    # 새로운 길 안내 텍스트 설정
                    self._banner_hold_text = getattr(world, 'nav_next_text', txt)
                    self._banner_hold_until = now + 3.0
                    line = getattr(world, 'nav_next_text', txt)

            # 배너 배경
            W, H = display.get_size()
            bar_h = int(H * 0.095)
            bar = pygame.Surface((W, bar_h), pygame.SRCALPHA)
            bar.fill((0, 0, 0, 170))
            display.blit(bar, (0, 0))

            # 방향별 강조색 (Sub3과 동일)
            color = (130, 220, 130) if 'left' in low else (120, 180, 255)

            # 상세 문구가 있으면 그걸 우선 사용 (없으면 nav_direction)
            surf = self._font_turn.render(line, True, color)
            rect = surf.get_rect(center=(W // 2, bar_h // 2))

            # 얇은 그림자
            shadow = self._font_turn.render(line, True, (20, 20, 20))
            display.blit(shadow, (rect.x + 2, rect.y + 2))
            display.blit(surf, rect)
        except Exception:
            pass

    def _load_wiper_icon(self):
        """와이퍼 아이콘 이미지 로드 (가로로 길게)"""
        try:
            # wiper.png 파일 로드
            wiper_image = pygame.image.load('wiper.png')
            # 가로로 길게 리사이즈 (80x30 픽셀)
            self._wiper_icon_surface = pygame.transform.scale(wiper_image, (80, 30))
            print("와이퍼 아이콘 로드 성공 (가로 길게)")
        except Exception as e:
            print(f"와이퍼 아이콘 로드 실패: {e}")
            # 실패 시 간단한 텍스트 아이콘 생성 (가로로 길게)
            self._wiper_icon_surface = pygame.Surface((80, 30), pygame.SRCALPHA)
            pygame.draw.rect(self._wiper_icon_surface, (100, 200, 255), (0, 0, 80, 30))
            font = pygame.font.Font(None, 16)
            text = font.render("WIPER", True, (255, 255, 255))
            text_rect = text.get_rect(center=(40, 15))
            self._wiper_icon_surface.blit(text, text_rect)

    def render_wiper_icon(self, display, world):
        """Sub3 방식 + 깜빡임 효과: HUD에 와이퍼 아이콘 렌더링"""
        try:
            # 와이퍼 상태 확인
            controller = getattr(world, 'controller', None)
            if not controller:
                return

            wiper_level = getattr(controller, '_wiper_level', 0)
            is_wiper_on = wiper_level > 0

            # 와이퍼가 꺼져있으면 아무것도 표시하지 않음
            if not is_wiper_on or not self._wiper_icon_surface:
                self._wiper_prev_level = 0  # 와이퍼 OFF 상태 기록
                return

            # === 와이퍼 켜짐 감지 (0 → 1): 깜빡임 시작 ===
            if self._wiper_prev_level == 0 and wiper_level > 0:
                self._wiper_blink_count = 0
                self._wiper_blink_visible = True
                self._wiper_blink_last = time.time()
                print("💧 와이퍼 켜짐 - 깜빡임 시작!")

            self._wiper_prev_level = wiper_level

            # === 깜빡임 로직 (처음 3번만) ===
            now = time.time()
            if self._wiper_blink_count < 6:  # 3번 깜빡임 = 6번 토글 (ON/OFF/ON/OFF/ON/OFF)
                # 0.3초마다 토글
                if now - self._wiper_blink_last >= 0.3:
                    self._wiper_blink_visible = not self._wiper_blink_visible
                    self._wiper_blink_last = now
                    self._wiper_blink_count += 1

                # 깜빡이는 중에 OFF 상태면 아이콘 숨김
                if not self._wiper_blink_visible:
                    return
            # 3번 깜빡임 완료 후에는 항상 표시

            # 와이퍼 텍스트 위치 (화면 하단에서 300px 위)
            text_x = 20  # HUD 좌측 패널 시작점
            text_y = display.get_height() - 300  # 화면 하단에서 300px 위

            # "Wiper:" 텍스트 표시
            font = pygame.font.Font(None, 24)
            wiper_text = font.render("Wiper:", True, (255, 255, 255))
            display.blit(wiper_text, (text_x, text_y))

            # 와이퍼 아이콘 위치 (텍스트 아래, 화면 하단에서 260px 위)
            icon_x = 110  # HUD 좌측 패널 중앙
            icon_y = display.get_height() - 260  # 화면 하단에서 260px 위

            # 와이퍼 아이콘 배경 (정사각형 비율로 복원)
            bg_width = 60  # 원래 정사각형 비율로 복원
            bg_height = 60  # 원래 정사각형 비율로 복원
            bg_surface = pygame.Surface((bg_width, bg_height), pygame.SRCALPHA)
            pygame.draw.rect(bg_surface, (0, 0, 0, 150), (0, 0, bg_width, bg_height), border_radius=10)
            display.blit(bg_surface, (icon_x - bg_width//2, icon_y - bg_height//2))

            # 와이퍼 아이콘 그리기 (원래 비율로 복원)
            icon_rect = self._wiper_icon_surface.get_rect(center=(icon_x, icon_y))
            display.blit(self._wiper_icon_surface, icon_rect)

        except Exception as e:
            print(f"와이퍼 아이콘 렌더링 오류: {e}")

    def render_blinker_icons(self, display, world):
        """Sub4 방식: HUD에 깜빡이 아이콘 렌더링 (좌측/우측 화면 중앙)"""
        try:
            # 안전한 깜빡이 상태 확인
            if not world or not hasattr(world, 'player') or not world.player:
                return

            try:
                current_lights = world.player.get_light_state()
                left_blinker = bool(current_lights & carla.VehicleLightState.LeftBlinker)
                right_blinker = bool(current_lights & carla.VehicleLightState.RightBlinker)
            except Exception:
                return

            if not left_blinker and not right_blinker:
                return

            # 깜빡임 효과 (Sub4와 동일)
            if not hasattr(self, '_blinker_blink_last'):
                self._blinker_blink_last = time.time()
                self._blinker_icon_visible = True

            now = time.time()
            if now - self._blinker_blink_last > 0.5:  # 0.5초 간격으로 깜빡임
                self._blinker_icon_visible = not self._blinker_icon_visible
                self._blinker_blink_last = now

            if not self._blinker_icon_visible:
                return  # 깜빡이 꺼진 상태에서는 표시하지 않음

            # Sub4 방식: 화살표 색상 (초록색)
            arrow_color = (0, 255, 0)  # 밝은 초록색
            arrow_size = 30

            # 좌측 깜빡이 아이콘 (화면 좌측 중앙) - Sub4와 동일
            if left_blinker:
                left_x = 50
                left_y = display.get_height() // 2  # 화면 중앙 높이
                self._draw_arrow(display, left_x, left_y, arrow_size, arrow_color, "left")

            # 우측 깜빡이 아이콘 (화면 우측 중앙) - Sub4와 동일
            if right_blinker:
                right_x = display.get_width() - 50
                right_y = display.get_height() // 2  # 화면 중앙 높이
                self._draw_arrow(display, right_x, right_y, arrow_size, arrow_color, "right")

        except Exception as e:
            # 오류 발생 시 조용히 무시 (프로그램 중단 방지)
            pass

    def _draw_arrow(self, display, x, y, size, color, direction):
        """Sub4와 완전히 동일한 화살표 그리기"""
        try:
            # 화살표 배경 (둥근 원) - Sub4와 동일
            bg_radius = size // 2 + 5
            bg_surface = pygame.Surface((bg_radius * 2, bg_radius * 2), pygame.SRCALPHA)
            pygame.draw.circle(bg_surface, (0, 0, 0, 120), (bg_radius, bg_radius), bg_radius)
            display.blit(bg_surface, (x - bg_radius, y - bg_radius))

            # 화살표 그리기 - Sub4와 동일
            if direction == "left":
                # 좌측 화살표 (◀)
                points = [
                    (x - size//2, y),           # 왼쪽 끝
                    (x + size//4, y - size//3),  # 위쪽
                    (x + size//4, y - size//6),  # 중간 위
                    (x + size//2, y - size//6),   # 오른쪽 위
                    (x + size//2, y + size//6),   # 오른쪽 아래
                    (x + size//4, y + size//6),   # 중간 아래
                    (x + size//4, y + size//3),   # 아래쪽
                ]
            else:  # right
                # 우측 화살표 (▶)
                points = [
                    (x + size//2, y),           # 오른쪽 끝
                    (x - size//4, y - size//3),  # 위쪽
                    (x - size//4, y - size//6),  # 중간 위
                    (x - size//2, y - size//6),  # 왼쪽 위
                    (x - size//2, y + size//6),  # 왼쪽 아래
                    (x - size//4, y + size//6),  # 중간 아래
                    (x - size//4, y + size//3),  # 아래쪽
                ]

            pygame.draw.polygon(display, color, points)
        except Exception:
            # 오류 발생 시 조용히 무시
            pass

    def render(self, display, world=None):
        if self._show_info:
            info_surface = pygame.Surface((220, self.dim[1]))
            info_surface.set_alpha(100)
            display.blit(info_surface, (0, 0))
            v_offset = 4
            bar_h_offset = 100
            bar_width = 106

            for item in self._info_text:
                if v_offset + 18 > self.dim[1]:
                    break
                if isinstance(item, list):
                    if len(item) > 1:
                        points = [(x + 8, v_offset + 8 + (1.0 - y) * 30) for x, y in enumerate(item)]
                        pygame.draw.lines(display, (255, 136, 0), False, points, 2)
                    item = None
                    v_offset += 18
                elif isinstance(item, tuple):
                    if isinstance(item[1], bool):
                        rect = pygame.Rect((bar_h_offset, v_offset + 8), (6, 6))
                        pygame.draw.rect(display, (255, 255, 255), rect, 0 if item[1] else 1)
                    else:
                        rect_border = pygame.Rect((bar_h_offset, v_offset + 8), (bar_width, 6))
                        pygame.draw.rect(display, (255, 255, 255), rect_border, 1)
                        f = (item[1] - item[2]) / (item[3] - item[2])
                        if item[2] < 0.0:
                            rect = pygame.Rect((bar_h_offset + f * (bar_width - 6), v_offset + 8), (6, 6))
                        else:
                            rect = pygame.Rect((bar_h_offset, v_offset + 8), (f * bar_width, 6))
                        pygame.draw.rect(display, (255, 255, 255), rect)
                    item = item[0]
                if item:  # At this point has to be a str.
                    surface = self._font_mono.render(item, True, (255, 255, 255))
                    display.blit(surface, (8, v_offset))
                v_offset += 18
        self._notifications.render(display)
        self.help.render(display)

        # === Sub4 방식: 하단 상태바 ===
        try:
            bar_h = 44
            bar = pygame.Surface((self.dim[0], bar_h), pygame.SRCALPHA)
            bar.fill((0, 0, 0, 170))
            display.blit(bar, (0, self.dim[1] - bar_h))

            spd = int(round(self._status_speed_kph))
            limit_val = getattr(world, 'hud_speed_limit_kph',
                                getattr(world, '_default_speed_limit_kph', self._status_speed_limit)) if world else self._status_speed_limit
            lim = int(round(limit_val)) if limit_val else 0
            next_text = self._status_next_text or 'Continue'
            over = spd > (float(lim) + 0.5)

            speed_txt = f"{spd:>3d} km/h"
            limit_txt = f"   |   Limit {lim:>2d} km/h   |   "
            next_txt = f"Next: {next_text}"

            # 중앙정렬 계산 및 순차 blit (색상: 과속시 속도만 빨강)
            speed_surf = self._font_status.render(speed_txt, True, (255, 50, 50) if over else (255, 255, 255))
            limit_surf = self._font_status.render(limit_txt, True, (255, 255, 255))
            next_surf = self._font_status.render(next_txt, True, (255, 255, 255))

            total_w = speed_surf.get_width() + limit_surf.get_width() + next_surf.get_width()
            start_x = (self.dim[0] - total_w) // 2
            y_pos = self.dim[1] - bar_h + (bar_h - speed_surf.get_height()) // 2

            display.blit(speed_surf, (start_x, y_pos))
            display.blit(limit_surf, (start_x + speed_surf.get_width(), y_pos))
            display.blit(next_surf, (start_x + speed_surf.get_width() + limit_surf.get_width(), y_pos))
        except Exception:
            pass

        # === 렌더링 순서 (뒤에 그려질수록 위에 표시됨) ===

        # 1. 상단 턴 배너
        if world:
            self.render_turn_banner(display, world)

        # 2. 중앙 오버레이(시작/종료): 화면 어둡게 + 큰 글자
        if self._center_overlay_active:
            overlay = pygame.Surface(self.dim, pygame.SRCALPHA)
            overlay.fill((0, 0, 0, self._center_dim_alpha))
            display.blit(overlay, (0, 0))
            lines = (self._center_text or "").split("\n")
            y = (self.dim[1] // 2) - (len(lines)*34)//2
            for line in lines:
                surf = self._font_center.render(line, True, (255, 255, 255))
                x = (self.dim[0] - surf.get_width()) // 2
                display.blit(surf, (x, y))
                y += surf.get_height() + 8

        # 3. 와이퍼 아이콘 (맨 앞에 표시)
        if world:
            self.render_wiper_icon(display, world)

        # 4. 깜빡이 아이콘 (맨 앞에 표시)
        if world:
            self.render_blinker_icons(display, world)


# ==============================================================================
# -- FadingText ----------------------------------------------------------------
# ==============================================================================


class FadingText(object):
    def __init__(self, font, dim, pos):
        self.font = font
        self.dim = dim
        self.pos = pos
        self.seconds_left = 0
        self.surface = pygame.Surface(self.dim)

    def set_text(self, text, color=(255, 255, 255), seconds=2.0):
        text_texture = self.font.render(text, True, color)
        self.surface = pygame.Surface(self.dim)
        self.seconds_left = seconds
        self.surface.fill((0, 0, 0, 0))
        self.surface.blit(text_texture, (10, 11))

    def tick(self, _, clock):
        delta_seconds = 1e-3 * clock.get_time()
        self.seconds_left = max(0.0, self.seconds_left - delta_seconds)
        self.surface.set_alpha(500.0 * self.seconds_left)

    def render(self, display):
        display.blit(self.surface, self.pos)


# ==============================================================================
# -- HelpText ------------------------------------------------------------------
# ==============================================================================


class HelpText(object):
    def __init__(self, font, width, height):
        lines = __doc__.split('\n')
        self.font = font
        self.dim = (680, len(lines) * 22 + 12)
        self.pos = (0.5 * width - 0.5 * self.dim[0], 0.5 * height - 0.5 * self.dim[1])
        self.seconds_left = 0
        self.surface = pygame.Surface(self.dim)
        self.surface.fill((0, 0, 0, 0))
        for n, line in enumerate(lines):
            text_texture = self.font.render(line, True, (255, 255, 255))
            self.surface.blit(text_texture, (22, n * 22))
            self._render = False
        self.surface.set_alpha(220)

    def toggle(self):
        self._render = not self._render

    def render(self, display):
        if self._render:
            display.blit(self.surface, self.pos)


# ==============================================================================
# -- CollisionSensor -----------------------------------------------------------
# ==============================================================================


class CollisionSensor(object):
    def __init__(self, parent_actor, hud):
        self.sensor = None
        self.history = []
        self._parent = parent_actor
        self.hud = hud
        world = self._parent.get_world()
        bp = world.get_blueprint_library().find('sensor.other.collision')
        self.sensor = world.spawn_actor(bp, carla.Transform(), attach_to=self._parent)
        # We need to pass the lambda a weak reference to self to avoid circular
        # reference.
        weak_self = weakref.ref(self)
        self.sensor.listen(lambda event: CollisionSensor._on_collision(weak_self, event))

    def get_collision_history(self):
        history = collections.defaultdict(int)
        for frame, intensity in self.history:
            history[frame] += intensity
        return history

    @staticmethod
    def _on_collision(weak_self, event):
        self = weak_self()
        if not self:
            return
        actor_type = get_actor_display_name(event.other_actor)
        self.hud.notification('Collision with %r' % actor_type)
        impulse = event.normal_impulse
        intensity = math.sqrt(impulse.x**2 + impulse.y**2 + impulse.z**2)
        self.history.append((event.frame, intensity))
        if len(self.history) > 4000:
            self.history.pop(0)

        # 월드에 충돌 정보 저장 (로깅용)
        world = self._parent.get_world()
        if not hasattr(world, 'collision_state'):
            world.collision_state = {'other_id': -1, 'impulse': 0.0}
        world.collision_state['other_id'] = event.other_actor.id
        world.collision_state['impulse'] = intensity


# ==============================================================================
# -- LaneInvasionSensor --------------------------------------------------------
# ==============================================================================


class LaneInvasionSensor(object):
    def __init__(self, parent_actor, hud):
        self.sensor = None
        self._parent = parent_actor
        self.hud = hud
        world = self._parent.get_world()
        bp = world.get_blueprint_library().find('sensor.other.lane_invasion')
        self.sensor = world.spawn_actor(bp, carla.Transform(), attach_to=self._parent)
        # We need to pass the lambda a weak reference to self to avoid circular
        # reference.
        weak_self = weakref.ref(self)
        self.sensor.listen(lambda event: LaneInvasionSensor._on_invasion(weak_self, event))

    @staticmethod
    def _on_invasion(weak_self, event):
        self = weak_self()
        if not self:
            return

        # 🚧 액터 파괴/재시작 상황 가드
        parent = getattr(self, "_parent", None)
        if parent is None:
            return
        try:
            if hasattr(parent, "is_alive") and not parent.is_alive:
                return
            world = parent.get_world()
        except Exception:
            return

        # 1) HUD 알림 (기존 그대로)
        lane_types_set = set(x.type for x in event.crossed_lane_markings)
        text = ['%r' % str(x).split()[-1] for x in lane_types_set]
        self.hud.notification('Crossed line %s' % ' and '.join(text))

        # 2) CSV 로그용: 시간/타입/색상 추출
        types, colors = [], []
        for m in event.crossed_lane_markings:
            t = getattr(m.type, "name", str(m.type))
            c = getattr(getattr(m, "color", None), "name", "")
            types.append(t)
            if c:
                colors.append(c)

        try:
            tsec = world.get_snapshot().timestamp.elapsed_seconds
        except Exception:
            tsec = 0.0

        # 🔒 큐 접근 강화: 여러 경로로 시도
        q = None
        # 1) 월드 객체에서 직접 접근
        q = getattr(world, "_lane_inv_queue", None)
        if q is None:
            # 2) 부모 차량에서 월드 재접근 시도
            try:
                parent_world = parent.get_world()
                if parent_world != world:
                    q = getattr(parent_world, "_lane_inv_queue", None)
            except Exception:
                pass
        if q is None:
            # 3) 글로벌 변수에서 찾기 (마지막 수단)
            try:
                import sys
                main_module = sys.modules.get('__main__')
                if main_module and hasattr(main_module, 'world') and hasattr(main_module.world, '_lane_inv_queue'):
                    q = main_module.world._lane_inv_queue
            except Exception:
                pass

        if q is not None:
            try:
                q.append((tsec, types, colors))
            except Exception as e:
                pass
        else:
            pass

        # ✅ 월드 상태 + 래치 윈도우(기본 0.5s) 저장
        mark_names = [getattr(m.type, "name", str(m.type)) for m in event.crossed_lane_markings]
        if not hasattr(world, 'lane_state'):
            world.lane_state = {}
        latch = float(os.getenv("LANE_INV_LATCH", "0.5"))
        world.lane_state.update({
            'markings': '|'.join(mark_names),
            'types': types,
            'colors': colors,
            'tsec': tsec,
            'latch_until': tsec + latch,  # ← 이 시간까지는 "침범 중"으로 본다
            'dirty': True                  # ← 아직 CSV에 안 쓴 새 이벤트 표시
        })

# ==============================================================================
# -- GnssSensor --------------------------------------------------------
# ==============================================================================


class GnssSensor(object):
    def __init__(self, parent_actor):
        self.sensor = None
        self._parent = parent_actor
        self.lat = 0.0
        self.lon = 0.0
        world = self._parent.get_world()
        bp = world.get_blueprint_library().find('sensor.other.gnss')
        self.sensor = world.spawn_actor(bp, carla.Transform(carla.Location(x=1.0, z=2.8)), attach_to=self._parent)
        # We need to pass the lambda a weak reference to self to avoid circular
        # reference.
        weak_self = weakref.ref(self)
        self.sensor.listen(lambda event: GnssSensor._on_gnss_event(weak_self, event))

    @staticmethod
    def _on_gnss_event(weak_self, event):
        self = weak_self()
        if not self:
            return
        self.lat = event.latitude
        self.lon = event.longitude


# ==============================================================================
# -- CameraManager -------------------------------------------------------------
# ==============================================================================


class CameraManager(object):
    def __init__(self, parent_actor, hud):
        self.sensor = None
        self.surface = None
        self._parent = parent_actor
        self.hud = hud
        self.recording = False
        self._camera_transforms = [
            carla.Transform(carla.Location(x=-5.5, z=2.8), carla.Rotation(pitch=-15)),
            carla.Transform(carla.Location(x=1.6, z=1.7))]
        self.transform_index = 1
        self.sensors = [
            ['sensor.camera.rgb', cc.Raw, 'Camera RGB'],
            ['sensor.camera.depth', cc.Raw, 'Camera Depth (Raw)'],
            ['sensor.camera.depth', cc.Depth, 'Camera Depth (Gray Scale)'],
            ['sensor.camera.depth', cc.LogarithmicDepth, 'Camera Depth (Logarithmic Gray Scale)'],
            ['sensor.camera.semantic_segmentation', cc.Raw, 'Camera Semantic Segmentation (Raw)'],
            ['sensor.camera.semantic_segmentation', cc.CityScapesPalette,
                'Camera Semantic Segmentation (CityScapes Palette)'],
            ['sensor.lidar.ray_cast', None, 'Lidar (Ray-Cast)']]
        world = self._parent.get_world()
        bp_library = world.get_blueprint_library()
        # ▶ Quality up a bit from 1280x720: 1536x864 (16:9, +44% pixels)
        INTERNAL_W = 1536
        INTERNAL_H = 864
        for item in self.sensors:
            bp = bp_library.find(item[0])
            if item[0].startswith('sensor.camera'):
                bp.set_attribute('image_size_x', str(INTERNAL_W))
                bp.set_attribute('image_size_y', str(INTERNAL_H))
                bp.set_attribute('sensor_tick', '0.033')  # keep 30fps first; if heavy → 0.04~0.05
                # (Note) Using ColorConverter.Raw so no additional post-processing cost
            elif item[0].startswith('sensor.lidar'):
                bp.set_attribute('range', '50')
            item.append(bp)
        self.index = None

    def toggle_camera(self):
        self.transform_index = (self.transform_index + 1) % len(self._camera_transforms)
        self.sensor.set_transform(self._camera_transforms[self.transform_index])

    def set_sensor(self, index, notify=True):
        index = index % len(self.sensors)
        needs_respawn = True if self.index is None \
            else self.sensors[index][0] != self.sensors[self.index][0]
        if needs_respawn:
            if self.sensor is not None:
                self.sensor.destroy()
                self.surface = None
            self.sensor = self._parent.get_world().spawn_actor(
                self.sensors[index][-1],
                self._camera_transforms[self.transform_index],
                attach_to=self._parent)
            # We need to pass the lambda a weak reference to self to avoid
            # circular reference.
            weak_self = weakref.ref(self)
            self.sensor.listen(lambda image: CameraManager._parse_image(weak_self, image))
        if notify:
            self.hud.notification(self.sensors[index][2])
        self.index = index

    def next_sensor(self):
        self.set_sensor(self.index + 1)

    def toggle_recording(self):
        self.recording = not self.recording
        self.hud.notification('Recording %s' % ('On' if self.recording else 'Off'))

    def render(self, display):
        if self.surface is not None:
            # ▶ Scale up internal 1536x864 image to full screen size for blit
            scaled = pygame.transform.smoothscale(self.surface, self.hud.dim)
            # If performance is heavy, use: pygame.transform.scale(self.surface, self.hud.dim)  # Faster but slightly rougher edges
            display.blit(scaled, (0, 0))

    @staticmethod
    def _parse_image(weak_self, image):
        self = weak_self()
        if not self:
            return
        if self.sensors[self.index][0].startswith('sensor.lidar'):
            points = np.frombuffer(image.raw_data, dtype=np.dtype('f4'))
            points = np.reshape(points, (int(points.shape[0] / 4), 4))
            lidar_data = np.array(points[:, :2])
            lidar_data *= min(self.hud.dim) / 100.0
            lidar_data += (0.5 * self.hud.dim[0], 0.5 * self.hud.dim[1])
            lidar_data = np.fabs(lidar_data) # pylint: disable=E1111
            lidar_data = lidar_data.astype(np.int32)
            lidar_data = np.reshape(lidar_data, (-1, 2))
            lidar_img_size = (self.hud.dim[0], self.hud.dim[1], 3)
            lidar_img = np.zeros(lidar_img_size)
            lidar_img[tuple(lidar_data.T)] = (255, 255, 255)
            self.surface = pygame.surfarray.make_surface(lidar_img)
        else:
            image.convert(self.sensors[self.index][1])
            array = np.frombuffer(image.raw_data, dtype=np.dtype("uint8"))
            array = np.reshape(array, (image.height, image.width, 4))
            array = array[:, :, :3]
            array = array[:, :, ::-1]
            self.surface = pygame.surfarray.make_surface(array.swapaxes(0, 1))
        if self.recording:
            image.save_to_disk('_out/%08d' % image.frame)


# ==============================================================================
# -- game_loop() ---------------------------------------------------------------
# ==============================================================================


def game_loop(args):
    pygame.init()
    pygame.font.init()
    pygame.joystick.init()  # Sub3 방식: 조이스틱 초기화 추가
    world = None

    try:
        client = carla.Client(args.host, args.port)
        client.set_timeout(10.0)

        client.load_world("Town04")

        # Sub3와 동일한 디스플레이 설정 (전체 화면 모드)
        display = pygame.display.set_mode(
            (0,0), pygame.FULLSCREEN)
        args.width, args.height = pygame.display.get_surface().get_size()

        hud = HUD(args.width, args.height)
        world = World(client.get_world(), hud, args)

        controller = DualControl(world, args.autopilot)
        world.controller = controller  # 컨트롤러를 월드에 연결 (로깅용)

        # === 연습 모드 초기 메시지 표시 ===
        world.show_practice_instruction()

        clock = pygame.time.Clock()
        # Adjust FPS based on quality setting (Sub4와 동일하게 60 FPS 고정)
        target_fps = 60
        while True:
            clock.tick_busy_loop(target_fps)
            if controller.parse_events(world, clock):
                return

            try:
                # === 연습 모드 처리 ===
                if getattr(world, 'practice_mode', False):
                    # 연습 모드 진행 (차량 고정은 tick()에서 처리)
                    world.check_practice_input()

                # === [NEW] 시작 카운트다운/대기 오버레이 처리 ===
                elif getattr(world, 'await_start', False) and not world.scenario_started:
                    # 카운트다운 진행
                    noww = time.time()
                    if world._start_count > 0 and noww >= world._start_next_wall:
                        world.hud.show_center_overlay(f"Scenario will start.\n{world._start_count}", dim_alpha=180)
                        world._start_count -= 1
                        world._start_next_wall = noww + 1.0
                    elif world._start_count == 0:
                        world.hud.show_center_overlay("Scenario will start.\nPress O (Circle) or 2 to start.", dim_alpha=180)
                        world._start_count = -1  # once

                world.tick(clock)
                world.render(display)
                pygame.display.flip()
                # [NEW] 월드가 종료 요청하면 루프 탈출
                if getattr(world, "request_quit", False):
                    break
            except Exception as e:
                print(f"[ERROR] Game loop error: {e}")
                break

    finally:

        if world is not None:
            world.destroy()

        pygame.quit()


# ==============================================================================
# -- main() --------------------------------------------------------------------
# ==============================================================================


def main():
    argparser = argparse.ArgumentParser(
        description='CARLA Manual Control Client')
    argparser.add_argument(
        '-v', '--verbose',
        action='store_true',
        dest='debug',
        help='print debug information')
    argparser.add_argument(
        '--host',
        metavar='H',
        default='127.0.0.1',
        help='IP of the host server (default: 127.0.0.1)')
    argparser.add_argument(
        '-p', '--port',
        metavar='P',
        default=2000,
        type=int,
        help='TCP port to listen to (default: 2000)')
    argparser.add_argument(
        '-a', '--autopilot',
        action='store_true',
        help='enable autopilot')
    argparser.add_argument(
        '--res',
        metavar='WIDTHxHEIGHT',
        default='1280x720',
        help='window resolution (default: 1280x720)')
    argparser.add_argument(
        '--camera-res',
        metavar='WIDTHxHEIGHT',
        default='1280x720',
        help='Camera sensor resolution (default: 1280x720)')
    argparser.add_argument(
        '--quality',
        choices=['low', 'medium', 'high'],
        default='medium',
        help='Graphics quality preset (default: medium)')
    argparser.add_argument(
        '--filter',
        metavar='PATTERN',
        default='vehicle.*',
        help='actor filter (default: "vehicle.*")')
    args = argparser.parse_args()

    args.width, args.height = [int(x) for x in args.res.split('x')]
    args.camera_width, args.camera_height = [int(x) for x in args.camera_res.split('x')]

    log_level = logging.DEBUG if args.debug else logging.INFO
    logging.basicConfig(format='%(levelname)s: %(message)s', level=log_level)

    logging.info('listening to server %s:%s', args.host, args.port)

    print(__doc__)

    try:

        game_loop(args)

    except KeyboardInterrupt:
        print('\nCancelled by user. Bye!')


if __name__ == '__main__':

    main()
