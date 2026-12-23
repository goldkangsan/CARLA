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
    Sub3 방식: 전방 신호등의 정지선까지 거리 계산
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
    def __init__(self, carla_world, hud, args, client=None):
        self.world = carla_world
        self.hud = hud
        self._client = client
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
        self.request_quit = False
        self._arrived_flag = False  # 목적지 도달 플래그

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

        # === 속도 제한 강제 설정 ===
        self.forced_speed_limit = 120.0  # km/h (90 → 120으로 상향)
        self.speed_limit_exception_waypoints = []  # 예외 waypoint 없음 (모두 120km/h)

        # --- Navigation configuration ---
        # 경유지 사용(필수 경유 좌표 통과)
        self.use_destination_only = False
        # Set your final destination here (최종 목적지: 18번째 waypoint - 좌회전!)
        self.destination_location = carla.Location(x=239.2, y=-246.6, z=0.0)
        # Backward-compatible placeholders (kept to avoid touching other code paths)
        self.waypoints = []
        self.current_waypoint_index = 0
        self.spawn_location = None

        # Indicator status
        self.indicator_status = "OFF"

        # ★ 시나리오-공통: 신호등 주기 강제 단축(1회만 수행)
        self._traffic_tuned = False

        # 🌧️ 지역별 날씨 효과 시스템
        # Sub3 방식: 복잡한 지역별 비 효과 변수들 제거

        self.apply_quality_settings()
        self.restart()
        self.world.on_tick(hud.on_world_tick)

        # 연습 모드 중에는 HUD 시간 정지
        self.hud._freeze_time = True  # 연습 모드 시작 시 시간 정지

        # 연습 모드 초기 메시지 표시
        self.show_practice_instruction()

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
        # 🚗 고정 위치에 스폰 (0910 스타일)
        fixed_spawn = carla.Transform(
            carla.Location(x=206.4, y=-356.7, z=1.5),
            carla.Rotation(yaw=-90.0)
        )
        self.player = self.world.try_spawn_actor(blueprint, fixed_spawn)

        if self.player is not None:
            print(f"✅ 플레이어 스폰 성공: ({fixed_spawn.location.x:.1f}, {fixed_spawn.location.y:.1f}, {fixed_spawn.location.z:.1f})")
        else:
            print(f"⚠️ 고정 좌표에 스폰 실패: ({fixed_spawn.location.x:.1f}, {fixed_spawn.location.y:.1f}, {fixed_spawn.location.z:.1f}) → 랜덤 위치로 시도")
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
        # ✅ 새로운 세분화된 waypoints 설정 (좌측 차선 변경 waypoint 추가!)
        # 사용자 제공 좌표들을 순서대로 추가 (여유 범위 50m로 오류 방지)
        start_loc = self.player.get_location()  # 0910 스타일: 플레이어 실제 스폰 위치 사용

        # 새로운 세분화된 waypoint들 (2~3번째에 차선 변경/안정화 waypoint 추가!)
        waypoint1 = carla.Location(x=243.8, y=-371.3, z=0.0)
        waypoint_lane_change = carla.Location(x=272.2, y=-364.8, z=0.0)  # ★ 2번째: 좌측 차선 변경 (NEW!)
        waypoint_stabilize = carla.Location(x=343.9, y=-329.7, z=0.0)    # ★ 3번째: 차선 안정화 (NEW!)
        waypoint2 = carla.Location(x=295.9, y=17.0, z=1.7)
        waypoint3 = carla.Location(x=190.3, y=8.1, z=7.6)
        waypoint4 = carla.Location(x=-97.4, y=6.1, z=9.3)
        waypoint5 = carla.Location(x=-262.9, y=5.8, z=1.8)
        waypoint6 = carla.Location(x=-342.9, y=5.6, z=0.1)
        waypoint7 = carla.Location(x=-510.0, y=70.1, z=0.0)
        waypoint8 = carla.Location(x=-514.7, y=209.6, z=0.0)
        waypoint9 = carla.Location(x=-487.6, y=340.9, z=0.0)
        waypoint10 = carla.Location(x=-181.3, y=434.8, z=0.0)
        waypoint11 = carla.Location(x=-15.3, y=326.6, z=0.0)
        waypoint12 = carla.Location(x=12.9, y=190.0, z=0.0)
        waypoint13 = carla.Location(x=11.4, y=-82.5, z=0.0)
        waypoint14 = carla.Location(x=14.6, y=139.2, z=0.0)  # 14번째 waypoint
        waypoint15 = carla.Location(x=16.9, y=-166.5, z=0.0)  # 15번째 waypoint
        # ★★★ 우회전 구간 복원 + 최종 좌회전! ★★★
        waypoint16 = carla.Location(x=201.8, y=-292.2, z=0.0)  # 16번째: 우회전 구간 (복원!)
        waypoint17 = carla.Location(x=200.9, y=-262.7, z=0.0)  # 17번째: 우회전 구간 (복원!)
        waypoint18 = carla.Location(x=239.2, y=-246.6, z=0.0)  # 18번째: 최종 좌회전 목적지!

        self.waypoints = [start_loc, waypoint1, waypoint_lane_change, waypoint_stabilize, waypoint2, waypoint3, waypoint4, waypoint5,
                         waypoint6, waypoint7, waypoint8, waypoint9, waypoint10, waypoint11,
                         waypoint12, waypoint13, waypoint14, waypoint15, waypoint16, waypoint17, waypoint18]
        self.current_waypoint_index = 1        # 다음 타겟=첫 번째 waypoint
        self.use_destination_only = False

        # 내비게이션 구축
        self.setup_navigation()

        # 초기 스폰 시 옆 차선에 차량 배치
        self.spawn_initial_vehicles()

        # ────────────────────────────────────────────
        # ✅ CSV 로깅 시스템 초기화 (시작 시점으로 미룸)
        # ────────────────────────────────────────────
        self.csv_file = None
        self.csv_writer = None
        self.log_enabled = False
        self._next_log_t = None
        self._prev_state = None
        self._log_buffer = []
        self._last_flush = time.time()
        self._raw_logging = False

        # 15 Hz 리샘플러/버퍼 상태 (성능 최적화: 50Hz → 15Hz, Sub3 방식)
        self._sample_dt = 1.0 / 15.0  # Sub3와 동일

        # Stop task/신호등 추적 상태
        self._stop_task_start_time = None
        self._traffic_prev_state_num = -1
        self._saw_green_since_last_red = False
        self._front_vehicle_prev_speed = {}
        self._front_stop_event_t_sim = None
        self._lead_vehicle_id = None

        # ────────────────────────────────────────────
        # (1) 고정된 신호등 시간으로 재설정
        #     └─ world.reload_world() 후에도 다시 호출되도록 flag 사용
        # ────────────────────────────────────────────
        if not self._traffic_tuned:
            self.setup_traffic_lights()  # Sub3 스타일 신호등 설정
            self._traffic_tuned = True

        # 신호등 주기 지속 적용을 위한 카운터 초기화
        self._light_cycle_apply_counter = 0

        # === 경로 선 시각화 설정 ===
        self._draw_route_lines = False  # 경로 선(디버그 라인) 표시 여부

        # ────────────────────────────────────────────
        # (2) Traffic Manager 설정 (0910 스타일 - 간단한 설정)
        #     └─ AI 차량들의 자연스러운 움직임을 위한 설정
        # ────────────────────────────────────────────
        try:
            # 0910 스타일: world에서 client 가져오기
            client = self._client
            tm = client.get_trafficmanager(8000)

            # 0910 스타일: 빠른 주행을 위한 설정
            tm.set_global_distance_to_leading_vehicle(2.0)  # 차간 거리 단축 (더 빠른 주행)
            tm.set_global_percentage_speed_difference(0.0)  # 속도 제한의 100%로 주행 (최대 속도)
            tm.set_hybrid_physics_mode(False)  # 하이브리드 물리 모드 비활성화 (더 빠른 주행)
            tm.set_respawn_dormant_vehicles(True)  # 멀리 있는 차량 재스폰

            print("🚦 Traffic Manager 설정 완료 (0910 스타일)")
        except Exception as e:
            print(f"Traffic Manager 설정 실패: {e}")

        # ────────────────────────────────────────────
        # ✅ 시작 시 비 내리기 설정 (더 강한 효과)
        # ────────────────────────────────────────────
        try:
            # 시작 시 맑은 날씨로 설정 (위치 기반 트리거로 나중에 비 시작)
            clear_weather = carla.WeatherParameters.ClearNoon
            self.world.set_weather(clear_weather)
            print("☀️ 시작 시 맑은 날씨 설정 완료 (위치 기반 비 트리거 대기)")

        except Exception as e:
            print(f"날씨 설정 실패: {e}")

        # ────────────────────────────────────────────
        # ✅ 해상도 제어 기능 제거 (성능 최적화)
        # ────────────────────────────────────────────
        print("🚀 해상도 제어 기능 제거로 성능 최적화 완료")

        # ────────────────────────────────────────────
        # ✅ 비 트리거 위치 표시 (디버깅용)
        # ────────────────────────────────────────────
        try:
            # 비 트리거 위치에 표시 (스폰 위치 50m 이내)
            rain_trigger = carla.Location(x=206.4, y=-346.0 + 50, z=0.0)  # 고속도로 진입 전 스폰에서 50m 앞
            self.world.debug.draw_string(
                rain_trigger,
                "RAIN TRIGGER",
                draw_shadow=False,
                color=carla.Color(255, 255, 0),  # 노란색
                life_time=30.0
            )
            print("🎯 비 트리거 위치 표시 완료 (x=147.8, y=1.7)")
        except Exception as e:
            print(f"트리거 위치 표시 실패: {e}")

    # ------------------------------------------------
    # 🌧️ Sub3 방식: 단순한 전역 날씨 시스템
    # ------------------------------------------------
    # 복잡한 지역별 비 효과는 제거하고 CARLA 내장 비 효과만 사용

    # ------------------------------------------------
    # util: 신호등 주기 조절
    # ------------------------------------------------
    def setup_traffic_lights(self):
        """신호등 초기 설정 (Sub3 스타일 - 자연스러운 신호등)"""
        try:
            # 모든 신호등을 초기에는 녹색으로 설정
            traffic_lights = self.world.get_actors().filter('traffic.traffic_light')

            for light in traffic_lights:
                light.set_state(carla.TrafficLightState.Green)
                light.set_green_time(8.0)
                light.set_yellow_time(2.0)
                light.set_red_time(2.0)  # 짧은 빨간불 시간

            print(f"[TRAFFIC] {len(list(traffic_lights))} traffic lights configured (R:2s, Y:2s, G:8s)")

            # 신호등 상태 추적용 변수 초기화
            self._tl_last = {}  # {light.id: (state, changed_at)}
            now = time.time()
            for light in traffic_lights:
                self._tl_last[light.id] = (light.get_state(), now)
                # 멈춰있는 신호등 해제
                if light.is_frozen():
                    light.freeze(False)

        except Exception as e:
            print(f"Traffic light setup failed: {e}")

    def update_traffic_lights(self):
        """신호등 상태 업데이트 (Sub3 스타일)"""
        if not hasattr(self, '_light_update_counter'):
            self._light_update_counter = 0

        self._light_update_counter += 1

        # 5프레임마다만 업데이트 (성능 최적화)
        if self._light_update_counter % 5 == 0:
            traffic_lights = self.world.get_actors().filter('traffic.traffic_light')
            for light in traffic_lights:
                if light.is_frozen():
                    light.freeze(False)  # 멈춰있는 신호등 해제
                light.set_green_time(8.0)
                light.set_yellow_time(2.0)
                light.set_red_time(2.0)

        # 2초마다 강제 상태 전환 체크
        if self._light_update_counter % 120 == 0:  # 2초마다 (60fps 기준)
            now = time.time()
            traffic_lights = self.world.get_actors().filter('traffic.traffic_light')
            for light in traffic_lights:
                st = light.get_state()
                lid = light.id
                prev = self._tl_last.get(lid)
                if not prev or prev[0] != st:
                    self._tl_last[lid] = (st, now)
                    continue

                # 빨간불이 너무 오래 지속되면 강제로 녹색으로 변경 (더 빠른 해제)
                if st == carla.TrafficLightState.Red and (now - prev[1]) > 1.5:  # 2.5초 → 1.5초로 단축
                    group = light.get_group_traffic_lights()
                    for l in (group if group else [light]):
                        l.set_state(carla.TrafficLightState.Green)
                        self._tl_last[l.id] = (carla.TrafficLightState.Green, now)

    def trigger_traffic_jam_lights(self):
        """6번째 waypoint 주변 신호등 빨간불 트리거 (일시적)"""
        try:
            # 6번째 waypoint 주변 신호등 제어
            waypoint6_location = self.waypoints[6]  # 6번째 waypoint: (-342.9, 5.6, 0.1)
            control_location = waypoint6_location
            print(f"🚦 6번째 waypoint 주변 신호등 제어: {control_location}")
            traffic_lights = self.world.get_actors().filter('traffic.traffic_light')

            triggered_count = 0
            for light in traffic_lights:
                # 신호등이 제어 위치 근처에 있는지 확인 (100m 반경)
                light_location = light.get_location()
                if control_location.distance(light_location) <= 100.0:
                    # 해당 신호등 그룹의 모든 신호등을 빨간불로 변경
                    group = light.get_group_traffic_lights()
                    for l in (group if group else [light]):
                        l.set_state(carla.TrafficLightState.Red)
                        l.set_red_time(5.0)  # 5초간만 빨간불 유지 (단축)
                        self._tl_last[l.id] = (carla.TrafficLightState.Red, time.time())
                        triggered_count += 1

            print(f"🚦 교통 정체 신호등 {triggered_count}개를 빨간불로 변경했습니다. (5초 후 녹색으로 복구)")

            # 5초 후에 신호등을 다시 녹색으로 복구하는 타이머 설정
            self._traffic_jam_light_timer = time.time() + 5.0

        except Exception as e:
            print(f"교통 정체 신호등 트리거 실패: {e}")

    def restore_traffic_lights_to_green(self):
        """6번째 waypoint 주변 신호등을 다시 녹색으로 복구"""
        try:
            # 6번째 waypoint 주변의 신호등들을 찾아서 녹색으로 복구
            waypoint6_location = self.waypoints[6]  # 6번째 waypoint: (-342.9, 5.6, 0.1)
            traffic_lights = self.world.get_actors().filter('traffic.traffic_light')

            restored_count = 0
            for light in traffic_lights:
                # 신호등이 6번째 waypoint 근처에 있는지 확인 (200m 반경)
                light_location = light.get_location()
                if waypoint6_location.distance(light_location) <= 200.0:
                    # 해당 신호등 그룹의 모든 신호등을 녹색으로 복구
                    group = light.get_group_traffic_lights()
                    for l in (group if group else [light]):
                        l.set_state(carla.TrafficLightState.Green)
                        l.set_green_time(8.0)  # 정상 녹색 시간으로 복구
                        self._tl_last[l.id] = (carla.TrafficLightState.Green, time.time())
                        restored_count += 1

            print(f"🚦 교통 정체 신호등 {restored_count}개를 녹색으로 복구했습니다. (차량들이 다시 주행 시작)")

        except Exception as e:
            print(f"신호등 복구 실패: {e}")

    def check_rain_trigger(self):
        """위치 기반 비 시작 트리거 (성능 최적화)"""
        # 성능 최적화: 60프레임마다만 체크 (1초에 1번)
        if not hasattr(self, '_rain_check_counter'):
            self._rain_check_counter = 0
        self._rain_check_counter += 1

        if self._rain_check_counter % 60 != 0:  # 60프레임마다만 실행
            return

        try:
            # ★★ 6번째 waypoint 이후에는 비 시작 트리거 완전 차단! ★★
            if hasattr(self, 'current_waypoint_index') and self.current_waypoint_index >= 6:
                # 6번째 이후에는 비가 절대 시작되지 않음
                if not hasattr(self, '_rain_permanently_disabled'):
                    print("☀️ 6번째 waypoint 도달 - 비 시작 트리거 영구 비활성화")
                    self._rain_permanently_disabled = True
                return

            # 비가 이미 시작되었으면 체크하지 않음
            if hasattr(self, 'rain_started') and self.rain_started:
                return

            # 차량 위치 확인
            player_location = self.player.get_location()

            # 비 시작 트리거 위치 (스폰 위치 50m 이내 - 0910 스타일)
            rain_trigger = carla.Location(x=206.4, y=-356.7 + 50, z=0.0)  # 0910 스타일 스폰에서 50m 앞
            trigger_distance = 150.0  # 150미터 반경 (더 큰 범위)

            # 거리 계산
            distance_to_trigger = player_location.distance(rain_trigger)

            # 디버깅: 거리 정보 출력 (10초마다)
            if not hasattr(self, '_last_debug_time'):
                self._last_debug_time = 0
            import time
            current_time = time.time()
            if current_time - self._last_debug_time > 10.0:  # 10초마다 출력
                print(f"🎯 비 트리거 디버깅: 현재 위치({player_location.x:.1f}, {player_location.y:.1f}), 트리거까지 거리: {distance_to_trigger:.1f}m")
                self._last_debug_time = current_time

            if distance_to_trigger <= trigger_distance:
                print("🌧️ 비 시작 트리거 활성화!")
                self.start_rain()
                self.rain_started = True

        except Exception as e:
            print(f"비 시작 트리거 체크 오류: {e}")

        # 비 그침 트리거 (6번째 waypoint 도달 시 - 렉 방지를 위해 빠르게)
        try:
            if hasattr(self, 'rain_started') and self.rain_started:
                # ★★ 6번째 waypoint 도달 시 비 그침 (렉 방지) ★★
                if hasattr(self, 'current_waypoint_index') and self.current_waypoint_index >= 6:
                    # Sub3 방식: 직접 날씨 변경
                    clear_weather = carla.WeatherParameters.ClearNoon
                    self.world.set_weather(clear_weather)
                    self.rain_started = False
                    print(f"☀️ 6번째 waypoint 도달로 비가 그쳤습니다! (현재 waypoint: {self.current_waypoint_index}/21)")
                    self.hud.notification("☀️ Rain has stopped!", seconds=3.0)
                    return

        except Exception as e:
            print(f"비 그침 트리거 체크 오류: {e}")

    def start_rain(self):
        """비 시작"""
        try:
            rain_weather = carla.WeatherParameters(
                cloudiness=80.0,
                precipitation=60.0,
                precipitation_deposits=70.0,
                wind_intensity=30.0,
                sun_azimuth_angle=70.0,
                sun_altitude_angle=30.0
            )
            self.world.set_weather(rain_weather)
            self.hud.notification("🌧️ Rain has started!", seconds=3.0)
            print("[WEATHER] Rain has started! (위치 기반 트리거)")

            # 해상도 제어 기능 제거 (성능 최적화)

        except Exception as e:
            print(f"비 시작 실패: {e}")

    def stop_rain(self):
        """비 그침 (Sub3 스타일 - 맑은 날씨로 변경)"""
        try:
            # Sub3처럼 맑은 날씨로 변경
            clear_weather = carla.WeatherParameters.ClearNoon
            self.world.set_weather(clear_weather)
            self.hud.notification("☀️ Rain has stopped!", seconds=3.0)
            print("[WEATHER] Rain has stopped! (Sub3 스타일 - 맑은 날씨)")

        except Exception as e:
            print(f"비 그침 실패: {e}")

    def show_wiper_notification(self):
        """와이퍼 3초간 자동 표시 (I자 표시)"""
        try:
            # 와이퍼 상태를 ON으로 설정하고 3초간 표시
            self.hud.notification("🧽 Wiper: ON (Auto)", seconds=3.0)

            # 와이퍼 I자 표시를 3초간 활성화
            if hasattr(self, 'camera_manager') and hasattr(self.camera_manager, '_wiper_level'):
                self.camera_manager._wiper_level = 1  # 와이퍼 레벨 설정
                # 3초 후 자동으로 끄기
                import threading
                def auto_disable_wiper():
                    import time
                    time.sleep(3.0)
                    if hasattr(self, 'camera_manager'):
                        self.camera_manager._wiper_level = 0
                        print("🧽 와이퍼 자동 표시 종료")

                threading.Thread(target=auto_disable_wiper, daemon=True).start()

            print("🧽 와이퍼 I자 자동 표시 (3초간)")
        except Exception as e:
            print(f"와이퍼 알림 실패: {e}")

    def trigger_traffic_lights_red(self):
        """신호등을 강제로 빨간불로 변경 (2초간)"""
        try:
            # 모든 신호등을 빨간불로 강제 변경
            traffic_lights = self.world.get_actors().filter('traffic.traffic_light')
            changed_count = 0

            for light in traffic_lights:
                try:
                    # 신호등을 빨간불로 강제 설정
                    light.set_state(carla.TrafficLightState.Red)
                    light.set_red_time(2.0)  # 빨간불 2초
                    light.set_yellow_time(0.0)  # 노란불 0초
                    light.set_green_time(0.0)  # 초록불 0초
                    changed_count += 1
                except Exception as e:
                    print(f"신호등 {light.id} 설정 실패: {e}")

            print(f"🚦 {changed_count}개 신호등을 빨간불로 강제 변경 (2초간)")

            # 2초 후 자동으로 녹색으로 복구
            import threading
            def auto_restore_lights():
                import time
                time.sleep(2.0)
                try:
                    for light in traffic_lights:
                        light.set_state(carla.TrafficLightState.Green)
                        light.set_red_time(2.0)
                        light.set_yellow_time(2.0)
                        light.set_green_time(10.0)
                    print("🚦 신호등 자동 복구 완료 (녹색)")
                except Exception as e:
                    print(f"신호등 복구 실패: {e}")

            threading.Thread(target=auto_restore_lights, daemon=True).start()

        except Exception as e:
            print(f"신호등 강제 변경 실패: {e}")

    def get_forced_speed_limit(self):
        """현재 waypoint에 따른 강제 속도 제한 반환"""
        try:
            # 현재 waypoint 인덱스 확인
            current_waypoint_idx = getattr(self, 'current_waypoint_index', 0)

            # 예외 waypoint들 (8번째, 16번째)에서는 60km/h 강제 설정
            if current_waypoint_idx in self.speed_limit_exception_waypoints:
                return 60.0  # 예외 구간에서는 60km/h로 강제 설정
            else:
                # 나머지 기본 구간에서는 강제로 120km/h
                return self.forced_speed_limit

        except Exception as e:
            print(f"속도 제한 확인 오류: {e}")
            return self.forced_speed_limit

    def change_weather_to_rain(self):
        """Sub3에서 잘 작동하는 비 날씨 설정"""
        rain_weather = carla.WeatherParameters(
            cloudiness=80.0,
            precipitation=60.0,
            precipitation_deposits=70.0,
            wind_intensity=30.0,
            sun_azimuth_angle=70.0,
            sun_altitude_angle=30.0
        )
        self.world.set_weather(rain_weather)
        print("[WEATHER] Rain has started! (Sub3 방식)")

    def next_weather(self, reverse=False):
        self._weather_index += -1 if reverse else 1
        self._weather_index %= len(self._weather_presets)
        preset = self._weather_presets[self._weather_index]
        self.hud.notification('Weather: %s' % preset[1])
        self.player.get_world().set_weather(preset[0])

    def tick(self, clock):
        self.hud.tick(self, clock)  # HUD/FPS는 항상 갱신

        # === 연습 모드 또는 시작 전: 차량 고정, 시나리오 로직 스킵 ===
        if getattr(self, 'practice_mode', False) or not self.scenario_started:
            try:
                self.player.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0))
            except Exception:
                pass
            return  # 시나리오 로직 모두 스킵

        # === 여기 아래는 '시작 후'에만 실행 ===

        # 🌧️ 위치 기반 비 시작 시스템 (성능 최적화)
        self.check_rain_trigger()

        # ★★ 추가 안전장치: 6번째 waypoint 도달 시 비 강제 그침 (렉 방지) ★★
        if hasattr(self, 'rain_started') and self.rain_started:
            if hasattr(self, 'current_waypoint_index') and self.current_waypoint_index >= 6:
                try:
                    clear_weather = carla.WeatherParameters.ClearNoon
                    self.world.set_weather(clear_weather)
                    self.rain_started = False
                    print(f"☀️ [안전장치] 6번째 waypoint 도달로 비 강제 그침! (현재: {self.current_waypoint_index}/21)")
                    self.hud.notification("☀️ Rain stopped (Performance)", seconds=3.0)
                except Exception as e:
                    print(f"비 그침 강제 실행 오류: {e}")

        # 🚦 신호등 상태 업데이트 (Sub3 스타일)
        self.update_traffic_lights()

        # === 여기 아래는 '시작 후'에만 실행 ===
        # 내비게이션 HUD 업데이트
        if hasattr(self, 'destination_set') and self.destination_set:
            self.update_navigation_hud()

        # AI 차량 스폰 및 관리
        self.spawn_ai_vehicles()

        # 혼잡 트리거: 플레이어가 기준좌표 근처로 오면 1회 발동 (안전한 접근)
        if not hasattr(self, 'jam_triggered'):
            try:
                if self.player and self.player.is_alive:
                    jam_origin = carla.Location(x=-270.4, y=16.1, z=0.5)
                    if self.player.get_location().distance(jam_origin) < 150.0:
                        self.spawn_traffic_jam(jam_origin, extra=15)
                        self.jam_triggered = True
            except Exception as e:
                print(f"혼잡 트리거 오류: {e}")

        # 신호등 강제 빨간불 트리거 (안전한 접근)
        if not hasattr(self, 'traffic_light_triggered'):
            try:
                if self.player and self.player.is_alive:
                    player_location = self.player.get_location()
                    traffic_light_trigger = carla.Location(x=45.4, y=-170.4, z=0.2)
                    trigger_distance = 50.0

                    if player_location.distance(traffic_light_trigger) <= trigger_distance:
                        print("🚦 신호등 강제 빨간불 트리거 활성화!")
                        self.trigger_traffic_lights_red()
                        self.traffic_light_triggered = True
            except Exception as e:
                print(f"신호등 트리거 오류: {e}")

        # 신호등 업데이트는 update_traffic_lights()에서 처리됨

        # 🚦 교통 정체 신호등 복구 타이머 체크
        if hasattr(self, '_traffic_jam_light_timer') and time.time() >= self._traffic_jam_light_timer:
            self.restore_traffic_lights_to_green()
            delattr(self, '_traffic_jam_light_timer')

        # ────────────────────────────────────────────
        # ✅ CSV 로깅 시스템 (20 Hz 리샘플 + 버퍼링)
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

        # --- Sub3 방식: Distance to the traffic light stop waypoint (meters) ---
        wp = self.world.get_map().get_waypoint(t.location, project_to_road=True)

        stop_wp_xy = (float('nan'), float('nan'))
        dist_to_stop_wp = float('nan')

        # 폴백 계산은 10프레임마다만 새로 돌려서 성능 절약 (Sub3 방식)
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

        # 가장 가까운 웨이포인트/차선 정보 (wp는 위에서 이미 정의됨)
        lane_loc = wp.transform.location if wp else carla.Location(0,0,0)
        lane_id = wp.lane_id if wp else 0
        lane_type = str(wp.lane_type) if wp else ''
        is_junc = int(wp.is_junction) if wp else 0
        speed_lim = self.get_forced_speed_limit()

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

        # Sub3 방식: attach traffic light features
        state_cur['stop_wp_xy'] = stop_wp_xy
        state_cur['dist_to_stop_wp_m'] = dist_to_stop_wp

        # attach lead features (nearest-hold; 굳이 보간 안함)
        state_cur['lead_id'] = lead_id
        state_cur['lead_loc'] = lead_loc
        state_cur['lead_vel'] = lead_vel3
        state_cur['lead_speed_ms'] = lead_spd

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

                # Sub3 방식: distance to TL stop waypoint at this interpolated pose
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
                    state_cur['tl_state_num'],  # Sub3 추가: 신호등 상태
                    stop_dist,                  # Sub3 추가: 신호등까지 거리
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

    def destroy(self):
        sensors = [
            self.camera_manager.sensor,
            self.collision_sensor.sensor,
            self.lane_invasion_sensor.sensor,
            self.gnss_sensor.sensor]
        for sensor in sensors:
            try:
                if sensor is not None:
                    sensor.stop()
                    sensor.destroy()
            except Exception as e:
                print(f"센서 파괴 중 오류: {e}")

        # AI 차량들 정리
        if hasattr(self, 'ai_vehicles'):
            for vehicle in self.ai_vehicles:
                try:
                    if vehicle is not None and vehicle.is_alive:
                        vehicle.destroy()
                except Exception as e:
                    print(f"AI 차량 파괴 중 오류: {e}")

        # 특정 차량들 정리
        if hasattr(self, 'specific_vehicles'):
            for vehicle in self.specific_vehicles:
                try:
                    if vehicle is not None and vehicle.is_alive:
                        vehicle.destroy()
                except Exception as e:
                    print(f"특정 차량 파괴 중 오류: {e}")

        # Flush remaining buffered rows
        if hasattr(self, '_log_buffer') and self._log_buffer and self.csv_writer:
            try:
                self.csv_writer.writerows(self._log_buffer)
            except Exception:
                pass

        # CSV 파일 닫기
        if hasattr(self, 'csv_file') and self.csv_file:
            self.csv_file.close()

        if self.player is not None:
            try:
                self.player.destroy()
            except Exception as e:
                print(f"플레이어 차량 파괴 중 오류: {e}")

    def setup_navigation(self):
        """Build a dense route using GlobalRoutePlanner.
        If use_destination_only=True, it traces from current vehicle location to the single destination."""
        try:
            m = self.world.get_map()
            self.route_planner = GlobalRoutePlanner(m, 2.0)

            if self.use_destination_only:
                # Start at the live vehicle position, end at a single destination
                start_loc = self.player.get_location()
                end_loc   = self.destination_location
                seg = self.route_planner.trace_route(start_loc, end_loc)
                if not seg:
                    raise RuntimeError(f"경로 계획 실패: {start_loc} -> {end_loc}")
                self.route = seg
                self.route_points = [wp.transform.location for (wp, _) in seg]
                # Keep waypoints list for HUD info compatibility (모든 waypoint 유지)
                # self.waypoints는 이미 설정되어 있으므로 그대로 유지
                self.current_waypoint_index = 1  # next = destination
            else:
                # (legacy path) user-provided waypoints → snap & stitch
                snapped = []
                for loc in self.waypoints:
                    wp = m.get_waypoint(loc, project_to_road=True, lane_type=carla.LaneType.Driving)
                    if not wp:
                        raise RuntimeError(f"유효하지 않은 waypoint: {loc}")
                    snapped.append(wp.transform.location)
                full_route = []
                for i in range(len(snapped) - 1):
                    seg = self.route_planner.trace_route(snapped[i], snapped[i+1])
                    if not seg:
                        raise RuntimeError(f"경로 계획 실패: {snapped[i]} -> {snapped[i+1]}")
                    if i > 0:
                        seg = seg[1:]
                    full_route.extend(seg)
                self.route = full_route
                self.route_points = [wp.transform.location for (wp, _) in full_route]

            # Common state
            self.destination_set = True
            self.current_route_index = 0
            self._offroute_frames = 0
            self.hud.notification(f'경로 설정됨: {len(self.route_points)}개 세분화 포인트')
            print(f"[NAV] Route points: {len(self.route_points)}")
        except Exception as e:
            self.destination_set = False
            self.hud.notification(f'내비게이션 오류: {str(e)}')
            print(f"[NAV][ERROR] {e}")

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
        if not getattr(self, "_offroute_frames", 0) > 60:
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

            # ★★★ 마지막 waypoint들(16, 17, 18)은 통과 범위 대폭 확대! ★★★
            is_final_waypoints = self.current_waypoint_index >= 16
            enter_range = 150.0 if is_final_waypoints else 80.0
            exit_range = 150.0 if is_final_waypoints else 80.0
            direct_pass_range = 100.0 if is_final_waypoints else 50.0
            exit_delta = 30.0 if is_final_waypoints else 10.0

            # 근접 감지 상태 초기화
            if not hasattr(self, '_waypoint_approach_state'):
                self._waypoint_approach_state = {'entered_50m': False, 'closest_distance': float('inf')}

            # 진입 감지 (마지막은 150m, 일반은 80m)
            if current_distance <= enter_range and not self._waypoint_approach_state['entered_50m']:
                self._waypoint_approach_state['entered_50m'] = True
                print(f"🎯 Waypoint {self.current_waypoint_index}에 {enter_range:.0f}m 내 진입 (거리: {current_distance:.1f}m) {'[최종 구간 확대 범위!]' if is_final_waypoints else ''}")

            # 가장 가까운 거리 업데이트
            if self._waypoint_approach_state['entered_50m']:
                if current_distance < self._waypoint_approach_state['closest_distance']:
                    self._waypoint_approach_state['closest_distance'] = current_distance

                # 멀어짐 감지 (마지막은 150m, 일반은 80m)
                if current_distance > exit_range:
                    if self.current_waypoint_index < len(self.waypoints)-1:
                        print(f"✅ Waypoint {self.current_waypoint_index}/{len(self.waypoints)-1} 통과 ({exit_range:.0f}m 이상으로 멀어짐, 현재 거리: {current_distance:.1f}m) {'[최종 구간!]' if is_final_waypoints else ''}")
                        print(f"📍 다음 목표: Waypoint {self.current_waypoint_index + 1} - {self.waypoints[self.current_waypoint_index + 1]}")
                        self.current_waypoint_index += 1
                        # 상태 초기화
                        self._waypoint_approach_state = {'entered_50m': False, 'closest_distance': float('inf')}

                # 가장 가까운 지점에서 멀어짐 (마지막은 30m, 일반은 10m)
                elif current_distance > self._waypoint_approach_state['closest_distance'] + exit_delta:
                    if self.current_waypoint_index < len(self.waypoints)-1:
                        print(f"✅ Waypoint {self.current_waypoint_index}/{len(self.waypoints)-1} 통과 (가장 가까운 지점에서 {exit_delta:.0f}m 이상 멀어짐, 현재 거리: {current_distance:.1f}m) {'[최종 구간!]' if is_final_waypoints else ''}")
                        print(f"📍 다음 목표: Waypoint {self.current_waypoint_index + 1} - {self.waypoints[self.current_waypoint_index + 1]}")
                        self.current_waypoint_index += 1
                        # 상태 초기화
                        self._waypoint_approach_state = {'entered_50m': False, 'closest_distance': float('inf')}

            # 직접 통과 (마지막은 100m, 일반은 50m)
            elif current_distance < direct_pass_range and self.current_waypoint_index < len(self.waypoints)-1:
                print(f"✅ Waypoint {self.current_waypoint_index}/{len(self.waypoints)-1} 직접 통과 (거리: {current_distance:.1f}m) {'[최종 구간 확대 범위!]' if is_final_waypoints else ''}")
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
        if self.nav_distance < 30.0:
            direction = "Arriving"

        # === 최종 waypoint 도달 시 시나리오 종료 (좌표 기반! waypoint 인덱스 무관!) ===
        # ★★ waypoint17 통과 + waypoint18까지 15m 이내 (좌표 기반 좌회전 완료 확인!) ★★
        if len(self.waypoints) >= 19:
            waypoint17_loc = self.waypoints[17]  # 우회전 구간 마지막
            waypoint18_loc = self.waypoints[18]  # 최종 좌회전 목적지

            distance_to_wp17 = loc.distance(waypoint17_loc)
            distance_to_final = loc.distance(waypoint18_loc)

            # waypoint17을 통과(50m 이상 멀어짐) + waypoint18에 접근(15m 이내)하면 종료
            if distance_to_wp17 > 50.0 and distance_to_final <= 15.0 and not self._arrived_flag:
                self._arrived_flag = True
                print(f"🎯 좌회전 완료! waypoint17에서 {distance_to_wp17:.1f}m 멀어짐 + waypoint18까지 {distance_to_final:.1f}m! 시나리오 완료!")

        self.nav_direction = direction
        self.nav_waypoint_info = f'{self.current_waypoint_index}/{len(self.waypoints)-1}'

        # === Sub3 방식: RoadOption 기반 상세 안내 (거리 포함) ===
        # 1) 기본값을 'Go Straight'로 통일
        next_text = "Go Straight"
        next_dist = self.nav_distance
        found = False

        # ★★★ 좌회전 안내: waypoint17 좌표 근처 (두 번째 좌표!)에서만 표시! ★★★
        if len(self.waypoints) >= 19:
            # waypoint17 좌표: (200.9, -262.7) - 두 번째 좌표 기준!
            waypoint17_loc = self.waypoints[17]
            waypoint18_loc = self.waypoints[18]  # 최종 좌회전 목적지

            distance_to_wp17 = loc.distance(waypoint17_loc)
            distance_to_wp18 = loc.distance(waypoint18_loc)

            # ★★ waypoint17(두 번째 좌표)에서 50m 이내면 좌회전 안내! ★★
            if distance_to_wp17 <= 50.0:
                next_text = "Turn Left"
                next_dist = distance_to_wp18  # waypoint18까지 거리 표시
                found = True
                # 강제 안내 적용 완료 - 아래 검색 스킵
                self.nav_next_text = f"Turn Left in {int(max(next_dist, 0))} m" if next_dist > 1.0 else "Turn Left now"
                self.nav_next_distance = float(next_dist)
                self.nav_direction = next_text
                print(f"🔔🔔🔔 좌회전 강제 안내! (wp17 근처: {distance_to_wp17:.1f}m, wp18까지: {distance_to_wp18:.1f}m)")
                return

        # route[j][1] 이 RoadOption (LANEFOLLOW 제외한 첫 기동을 검색)
        for j in range(self.current_route_index + 1, len(self.route)):
            opt = self.route[j][1]
            name = getattr(opt, "name", str(opt)).upper()
            if "LANE" in name and "FOLLOW" in name:
                continue
            maneuver = self._roadopt_to_text(opt)
            dist_to_maneuver = self._distance_along_route(loc, self.current_route_index, j)

            # ★★ 차선 변경은 300m 이내에서만 안내 (그 외는 직진으로 표시) ★★
            if ("Change Lane" in maneuver or "Move to Lane" in maneuver) and dist_to_maneuver > 300.0:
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

        # 3) 최종 HUD 텍스트
        self.nav_next_text = _format_nav_text(next_text, next_dist)
        self.nav_next_distance = float(next_dist) if math.isfinite(next_dist) else 0.0
        self.nav_direction = next_text  # 기본 방향도 업데이트

        # --- Route visualization (연속선 표시) ---
        if getattr(self, "_draw_route_lines", False):
            try:
                # 프레임 스로틀링: 2프레임에 1번만 그리기
                if (getattr(self.hud, "frame", 0) % 2) != 0:
                    return  # 격프레임만 그리기

                # 색/두께/수명/Z-offset
                col_route = carla.Color(18, 42, 66)   # 어두운 톤
                thickness = 0.02                      # 얇게
                life = 0.6                            # 수명 길게 → 깜빡임 방지
                z_off = 0.15                          # 지면에서 띄워 Z-fighting 최소화

                # 차량 주변 일부만 (뒤 5 ~ 앞 60 포인트)
                start = max(0, self.current_route_index - 5)
                end   = min(len(self.route_points) - 1, self.current_route_index + 60)

                # 연속선: step=2로 절반만 그려 부하 감소
                for i in range(start, end, 2):
                    p0 = self.route_points[i]   + carla.Location(z=z_off)
                    p1 = self.route_points[i+1] + carla.Location(z=z_off)
                    self.world.debug.draw_line(p0, p1, thickness=thickness,
                                               color=col_route, life_time=life)
            except Exception:
                pass

    def spawn_ai_vehicles(self):
        """AI 차량들을 스폰하고 관리 (Pilot_Sub2_0910.py 방식)"""
        if not hasattr(self, 'ai_vehicles_spawned'):
            self.ai_vehicles_spawned = False
            self.ai_vehicles = []

        # 한 번만 스폰
        if not self.ai_vehicles_spawned:
            try:
                # 스폰 포인트들 가져오기
                spawn_points = self.world.get_map().get_spawn_points()
                print(f"사용 가능한 스폰 포인트: {len(spawn_points)}개")

                # AI 차량 스폰 (더 많은 차량으로 증가)
                vehicles_to_spawn = min(10, len(spawn_points))  # 20대 → 10대로 절반 감소

                # 4바퀴 이상만 선택(자전거/오토바이 제외)
                all_bps = self.world.get_blueprint_library().filter('vehicle.*')
                blueprints = [bp for bp in all_bps
                              if bp.has_attribute('number_of_wheels')
                              and int(bp.get_attribute('number_of_wheels').as_int()) >= 4]

                for i in range(vehicles_to_spawn):
                    try:
                        blueprint = random.choice(blueprints)

                        # 차량 색상 랜덤 설정
                        if blueprint.has_attribute('color'):
                            color = random.choice(blueprint.get_attribute('color').recommended_values)
                            blueprint.set_attribute('color', color)

                        # 차량 스폰 (안전한 스폰)
                        vehicle = self.world.try_spawn_actor(blueprint, spawn_points[i])

                        if vehicle is not None and vehicle.is_alive:
                            # 자동주행 활성화
                            vehicle.set_autopilot(True)

                            # Traffic Manager 개별 설정 (안전한 접근)
                            try:
                                if hasattr(self, '_client') and self._client:
                                    client = self._client
                                    tm = client.get_trafficmanager(8000)
                                    tm.distance_to_leading_vehicle(vehicle, 2.0)
                                    tm.vehicle_percentage_speed_difference(vehicle, 0.0)
                                    tm.ignore_lights_percentage(vehicle, 100.0)
                            except Exception as e:
                                print(f"차량 {i} Traffic Manager 설정 실패: {e}")

                            self.ai_vehicles.append(vehicle)
                        else:
                            print(f"차량 {i} 스폰 실패 또는 파괴됨")
                    except Exception as e:
                        print(f"차량 {i} 스폰 중 오류: {e}")
                        continue

                self.ai_vehicles_spawned = True
                print(f"🚗 총 {len(self.ai_vehicles)}대의 AI 차량이 스폰되었습니다.")

            except Exception as e:
                print(f"AI 차량 스폰 중 오류: {e}")

    def spawn_initial_vehicles(self):
        """초기 스폰 시 플레이어 옆 차선에 차량 1-2대 배치"""
        try:
            # 플레이어 위치 기준으로 옆 차선 찾기
            player_location = self.player.get_location()
            player_wp = self.world.get_map().get_waypoint(player_location, project_to_road=True, lane_type=carla.LaneType.Driving)

            if not player_wp:
                print("초기 차량 스폰 실패: 플레이어 위치에서 도로 웨이포인트 없음")
                return

            # 왼쪽 차선과 오른쪽 차선 찾기
            left_lane = player_wp.get_left_lane()
            right_lane = player_wp.get_right_lane()

            # 차량 블루프린트 준비
            all_bps = self.world.get_blueprint_library().filter('vehicle.*')
            blueprints = [bp for bp in all_bps
                          if bp.has_attribute('number_of_wheels')
                          and int(bp.get_attribute('number_of_wheels').as_int()) >= 4]

            spawned_count = 0

            # 왼쪽 차선에 차량 여러 대 스폰
            if left_lane and left_lane.lane_type == carla.LaneType.Driving:
                for i in range(3):  # 왼쪽 차선에 3대 스폰
                    blueprint = random.choice(blueprints)
                    if blueprint.has_attribute('color'):
                        color = random.choice(blueprint.get_attribute('color').recommended_values)
                        blueprint.set_attribute('color', color)

                    # 왼쪽 차선에 차량 배치 (플레이어보다 앞쪽으로 여러 대)
                    spawn_location = left_lane.transform.location + carla.Location(x=0, y=10 + i*15, z=0)
                    spawn_transform = carla.Transform(spawn_location, left_lane.transform.rotation)

                    vehicle = self.world.try_spawn_actor(blueprint, spawn_transform)
                    if vehicle:
                        vehicle.set_autopilot(True)
                        # 초기 스폰 차량 - 신호등 무시로 자유 주행
                        try:
                            tm = self._client.get_trafficmanager(8000)
                            tm.ignore_lights_percentage(vehicle, 100.0)  # 신호등 완전 무시
                        except Exception as e:
                            print(f"초기 차량 Traffic Manager 설정 실패: {e}")
                        self.ai_vehicles.append(vehicle)
                        spawned_count += 1
                print(f"왼쪽 차선에 초기 차량 3대 스폰 성공")

            # 오른쪽 차선에 차량 여러 대 스폰
            if right_lane and right_lane.lane_type == carla.LaneType.Driving:
                for i in range(2):  # 오른쪽 차선에 2대 스폰
                    blueprint = random.choice(blueprints)
                    if blueprint.has_attribute('color'):
                        color = random.choice(blueprint.get_attribute('color').recommended_values)
                        blueprint.set_attribute('color', color)

                    # 오른쪽 차선에 차량 배치 (플레이어보다 뒤쪽으로 여러 대)
                    spawn_location = right_lane.transform.location + carla.Location(x=0, y=-5 - i*15, z=0)
                    spawn_transform = carla.Transform(spawn_location, right_lane.transform.rotation)

                    vehicle = self.world.try_spawn_actor(blueprint, spawn_transform)
                    if vehicle:
                        vehicle.set_autopilot(True)
                        # 초기 스폰 차량 - 신호등 무시로 자유 주행
                        try:
                            tm = self._client.get_trafficmanager(8000)
                            tm.ignore_lights_percentage(vehicle, 100.0)  # 신호등 완전 무시
                        except Exception as e:
                            print(f"초기 차량 Traffic Manager 설정 실패: {e}")
                        self.ai_vehicles.append(vehicle)
                        spawned_count += 1
                print(f"오른쪽 차선에 초기 차량 2대 스폰 성공")

            print(f"🚗 초기 차량 {spawned_count}대 스폰 완료")

        except Exception as e:
            print(f"초기 차량 스폰 중 오류: {e}")

    def spawn_specific_vehicles(self):
        """5번째 waypoint 위치에 교통 정체 차량들을 스폰"""
        if not hasattr(self, 'specific_vehicles'):
            self.specific_vehicles = []

        try:
            # 5번째 waypoint 위치에 교통 정체 생성
            waypoint5_location = self.waypoints[5]  # 5번째 waypoint: (-262.9, 5.8, 1.8)
            print(f"📍 5번째 waypoint 위치에 차량 스폰: {waypoint5_location}")
            self.spawn_traffic_jam(waypoint5_location, spacing=2.0, jam_size=30, extra=20)  # 총 50대 차량

        except Exception as e:
            print(f"교통 정체 차량 스폰 중 오류: {e}")

    # ------------------------------------------------
    # (2) 2차 구간(시나리오 2) 로드
    # ------------------------------------------------
    def load_second_leg(self):
        # 2차 목적지는 필요에 따라 수정
        self.waypoints = [
            carla.Location(x=-37.7,  y=5.4,   z=1.5),   # 혼잡 시작점
            carla.Location(x=-120.0, y=80.0,  z=1.5)    # 최종 도착지
        ]
        self.setup_navigation()
        self.hud.notification('▶ Scenario 2: Heavy-Traffic Route Loaded')

    # ------------------------------------------------
    # (3) 혼잡 구간 차량 대량 스폰 (웨이포인트 기반)
    # ------------------------------------------------
    def spawn_traffic_jam(self, origin, spacing=2.0, jam_size=60, extra=30):
        if hasattr(self, 'jam_spawned') and self.jam_spawned:
            return

        # 도로 웨이포인트 찾기
        m = self.world.get_map()
        wp = m.get_waypoint(origin, project_to_road=True, lane_type=carla.LaneType.Driving)
        if not wp:
            print("혼잡 스폰 실패: 도로 웨이포인트 없음")
            return

        # 0910 스타일: 신호등 먼저 빨간불 → 차량 스폰 순서로 변경
        print("🚦 신호등 먼저 빨간불로 변경 → 차량 스폰 시작...")

        # 1단계: 신호등 먼저 강제 빨간불로 변경
        print("🚦 1단계: 신호등 강제 빨간불 전환...")
        traffic_lights = self.world.get_actors().filter('traffic.traffic_light')
        triggered_count = 0

        for light in traffic_lights:
            light_location = light.get_location()
            # origin 위치 주변 100m 반경의 신호등들 찾기
            if origin.distance(light_location) <= 100.0:
                # 해당 신호등 그룹의 모든 신호등을 빨간불로 강제 변경
                group = light.get_group_traffic_lights()
                for l in (group if group else [light]):
                    l.set_state(carla.TrafficLightState.Red)
                    l.set_green_time(0.0)      # 녹색 시간 0초
                    l.set_yellow_time(0.0)    # 노란색 시간 0초
                    l.set_red_time(100.0)     # 빨간색 시간 100초 (충분히 긴 시간)
                    self._tl_last[l.id] = (carla.TrafficLightState.Red, time.time())
                    triggered_count += 1

        print(f"🚦 신호등 {triggered_count}개를 강제 빨간불로 변경했습니다.")

        # 2단계: 신호등 변경 동기화
        self.world.tick()
        print("✅ 신호등 빨간불 전환 완료 - 이제 차량 스폰 시작")

        # 플레이어 위치 기준으로 더 넓은 범위의 차선 수집
        lanes = [wp]

        # 왼쪽 차선들을 찾기 (최대 3개)
        current_wp = wp
        for _ in range(3):
            left_lane = current_wp.get_left_lane()
            if left_lane and left_lane.lane_type == carla.LaneType.Driving:
                lanes.append(left_lane)
                current_wp = left_lane
            else:
                break

        # 오른쪽 차선들도 찾기 (최대 3개)
        current_wp = wp
        for _ in range(3):
            right_lane = current_wp.get_right_lane()
            if right_lane and right_lane.lane_type == carla.LaneType.Driving:
                lanes.append(right_lane)
                current_wp = right_lane
            else:
                break

        print(f"🔍 발견된 차선 수: {len(lanes)}개 (플레이어 위치 기준)")

        all_bps = self.world.get_blueprint_library().filter('vehicle.*')
        # 기본은 4바퀴 이상(이륜차 제외). 이륜차도 섞고 싶으면 >= 2로 낮추세요.
        bps = [bp for bp in all_bps
               if bp.has_attribute('number_of_wheels')
               and int(bp.get_attribute('number_of_wheels').as_int()) >= 4]
        # 중복 최소화: 한 번씩 다 쓰고 다시 섞어서 사용
        import itertools
        bp_pool = bps[:]
        random.shuffle(bp_pool)
        bp_cycle = itertools.cycle(bp_pool)
        spawned = 0
        total_size = jam_size + int(extra)  # 기본 + 추가분

        # 각 차선마다 차량 수 계산
        per_lane = math.ceil(total_size / len(lanes))

        for lane_idx, base in enumerate(lanes):
            cur = base
            lane_spawned = 0

            # 각 차선마다 최소 3대씩은 스폰하도록 보장
            min_per_lane = 3
            max_per_lane = max(min_per_lane, per_lane)

            for i in range(max_per_lane):
                tr = cur.transform  # 차선 중심/방향 정렬
                bp = next(bp_cycle)
                # 🔸 색상 랜덤(가능한 블루프린트만)
                if bp.has_attribute('color'):
                    colors = bp.get_attribute('color').recommended_values
                    if colors:
                        bp.set_attribute('color', random.choice(colors))
                v = self.world.try_spawn_actor(bp, tr)

                if v:
                    v.set_autopilot(True)
                    try:
                        tm = self._client.get_trafficmanager(8000)
                        tm.distance_to_leading_vehicle(v, 1.0)  # 혼잡 구간에서는 더 가까운 거리

                        # 🔸 개체별 속도 편차로 흐릿한 다양성(너무 균일하면 부자연스러움)
                        slow = -90.0 if i < max_per_lane // 2 else -40.0
                        jitter = random.uniform(-5.0, +5.0)   # 개체별 ±5% 변조
                        tm.vehicle_percentage_speed_difference(v, slow + jitter)
                    except Exception as e:
                        print(f"혼잡 차량 {i} Traffic Manager 설정 실패: {e}")

                    self.ai_vehicles.append(v)
                    spawned += 1
                    lane_spawned += 1
                    print(f"✅ 차선 {lane_idx}에 차량 {lane_spawned}번째 스폰 성공")

                # 같은 차선 위로 spacing만큼 전진
                nxts = cur.next(spacing)
                if not nxts:
                    break
                cur = nxts[0]

            print(f"🚗 차선 {lane_idx} 스폰 완료: {lane_spawned}대")

        self.jam_spawned = True
        print(f'[Scenario2] Jam spawned: {spawned}/{total_size} (extra: {extra}) on {len(lanes)} lanes')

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
                self.hud.show_center_overlay("Scenario will start in 3", dim_alpha=180)
                print("🎉 연습 완료! 카운트다운 시작...")
            else:
                # 다음 단계 안내 표시
                self.show_practice_instruction()

    # === 시나리오 시작 API ===
    def start_scenario(self):
        if self.scenario_started:
            return
        self.scenario_started = True
        self.await_start = False
        self._scenario_start_time = time.time()  # 시나리오 시작 시간 기록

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

        self._ensure_logging_open()
        self.log_enabled = True
        self._next_log_t = None
        self._prev_state = None
        self.hud.hide_center_overlay()
        print("🚀 시나리오 시작!")

    def _ensure_logging_open(self):
        if self.csv_file:
            return
        import csv, pathlib, datetime
        # 현재 작업 디렉토리에 Logs 폴더 생성 (권한 문제 해결)
        log_dir = pathlib.Path('./Logs')
        log_dir.mkdir(parents=True, exist_ok=True)
        csv_fp = log_dir / f'[sub2]_vehicle_data_{datetime.datetime.now():%Y%m%d_%H%M%S}.csv'
        self.csv_file = csv_fp.open('w', newline='')
        self.csv_writer = csv.writer(self.csv_file)
        self.csv_writer.writerow([
            'frame_id','simulation_timestamp','real_timestamp','steer','throttle','brake',
            'speed','velocity_x','velocity_y','velocity_z','acceleration_x','acceleration_y','acceleration_z',
            'weather_rain','light_state',
            'traffic_light_state',   # 0=Green,1=Red,2=Yellow,-1=Unknown (Sub3 추가)
            'dist_to_tl_stop_wp_m',  # 신호등 정지선까지 거리 (Sub3 추가)
            'waypoint_x','waypoint_y','loc_x','loc_y','loc_z','yaw','pitch','roll',
            'lane_id','lane_type','is_junction','speed_limit','collision_other_id','collision_impulse','lane_markings',
            'player_stopped','wiper_level','lead_vehicle_id','lead_loc_x','lead_loc_y','lead_loc_z',
            'lead_vel_x','lead_vel_y','lead_vel_z','lead_speed_ms','front_vehicle_stop','stop_task_start_time',
            'lane_invaded','lane_inv_types','lane_inv_colors','lane_inv_time'
        ])

    def _roadopt_to_text(self, opt) -> str:
        """GlobalRoutePlanner의 road option을 안내 문구로 변환 (구간별 필터링)"""
        name = getattr(opt, "name", str(opt)).upper()

        # 현재 waypoint 인덱스 확인
        current_wp_idx = getattr(self, 'current_waypoint_index', 0)

        # 1️⃣ 직진 처리 (최우선)
        if "STRAIGHT" in name or "LANEFOLLOW" in name:
            return "Go Straight"

        # 2️⃣ 차선 변경 처리 (차선 번호로 표시)
        # ★★★ 3번째 waypoint 이전에는 우측 차선 변경 절대 표시 안함! ★★★
        if "CHANGELANERIGHT" in name:
            if current_wp_idx < 3:
                return "Go Straight"  # 초반에는 우측 차선 변경 차단
            elif current_wp_idx >= 14:
                return "Move to Lane 4"  # 14번째 이후(16번째 근처)는 4차선으로 표시
            else:
                return "Move to Lane 3"  # 3~13번째는 3차선으로 표시

        # 좌측 차선 변경 (11번째 이전까지만 표시)
        if "CHANGELANELEFT" in name:
            if current_wp_idx < 11:
                return "Move to Lane 3"  # 3차선으로 표시
            else:
                return "Go Straight"  # 11번째 이후는 차단

        # 3️⃣ 좌우회전 처리
        # ★★★ Turn Left: waypoint17 좌표 기준 (두 번째 좌표!) ★★★
        # ★★★ Turn Right 차단 구간: 4~5번째, 18번째 (최종 좌회전 구간) ★★★
        if "LEFT" in name:
            if "SLIGHT" in name:
                return "Slight Left"
            else:
                # Turn Left: waypoint17 (200.9, -262.7)에서 50m 이내면 허용!
                try:
                    if hasattr(self, 'player') and self.player and len(self.waypoints) >= 18:
                        current_loc = self.player.get_location()
                        waypoint17_loc = self.waypoints[17]  # 두 번째 좌표
                        distance_to_wp17 = current_loc.distance(waypoint17_loc)

                        if distance_to_wp17 <= 50.0:
                            return "Turn Left"  # waypoint17 근처면 좌회전 허용!
                except Exception:
                    pass
                return "Go Straight"  # 그 외에는 차단

        if "RIGHT" in name:
            if "SLIGHT" in name:
                return "Slight Right"
            else:
                # Turn Right 차단 구간 (4~5번째, 18번째는 좌회전 구간)
                if (4 <= current_wp_idx <= 5) or (current_wp_idx >= 18):
                    return "Go Straight"  # 특정 구간에서는 Turn Right 차단
                else:
                    return "Turn Right"  # 15~17번째 우회전 허용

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

# ==============================================================================
# -- DualControl (Steering Wheel + Keyboard) -----------------------------------
# ==============================================================================


class DualControl(object):
    def __init__(self, world, start_in_autopilot):
        self._world = world  # Keep reference for advanced features
        self._autopilot_enabled = start_in_autopilot
        if isinstance(world.player, carla.Vehicle):
            self._control = carla.VehicleControl()
            world.player.set_autopilot(self._autopilot_enabled)
            # ▶ 시작부터 Drive 모드 보장
            self._control.manual_gear_shift = False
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

        # Initialize joystick/steering wheel
        pygame.joystick.init()
        joystick_count = pygame.joystick.get_count()
        if joystick_count > 1:
            raise ValueError("Please Connect Just One Joystick")

        self._joystick = pygame.joystick.Joystick(0)
        self._joystick.init()

        self._parser = ConfigParser()
        self._parser.read('wheel_config.ini')
        self._steer_idx = int(self._parser.get('G29 Racing Wheel', 'steering_wheel'))
        self._throttle_idx = int(self._parser.get('G29 Racing Wheel', 'throttle'))
        self._brake_idx = int(self._parser.get('G29 Racing Wheel', 'brake'))
        self._reverse_idx = int(self._parser.get('G29 Racing Wheel', 'reverse'))
        self._handbrake_idx = int(self._parser.get('G29 Racing Wheel', 'handbrake'))

        # Blinker state
        self._left_blinker_on = False
        self._right_blinker_on = False
        self._left_button_prev = False
        self._right_button_prev = False

        # 와이퍼 상태 초기화
        self._wiper_level = 0
        self._l3_button_prev = False
        # ○(Circle) / Camera-toggle 버튼 인덱스
        self._btn_circle = 1
        self._btn_camera_toggle = 2

        # ── 페달 데드존(노이즈 무시)
        self._throttle_deadzone = 0.02
        self._brake_deadzone = 0.08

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
        self._creep_target_kph = 8.0
        self._creep_min_throttle = 0.08
        self._creep_kp = 0.05
        self._creep_max_throttle = 0.30
        self._creep_deadband_kph = 0.05
        # 정지 탈출 킥(anti-stiction)
        self._creep_kick_throttle = 0.18
        self._creep_kick_kph = 0.5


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
                    world.hud.show_center_overlay("Scenario will start in 3", dim_alpha=180)
                    continue

                # === 연습 모드 중에는 Circle/Camera 버튼 무시 ===
                if getattr(world, 'practice_mode', False):
                    # 연습 모드 중에는 R3 외의 버튼 무시
                    continue

                # === 시작/종료 대기 상태에서의 O(○)/카메라 토글 처리 (연습 모드가 아닐 때만) ===
                if getattr(world, 'await_start', False) and event.button in (self._btn_circle, self._btn_camera_toggle):
                    world.start_scenario()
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
                        # 와이퍼 토글 (Sub1과 동일)
                        if not hasattr(self, '_wiper_level'):
                            self._wiper_level = 0
                        self._wiper_level = 1 if self._wiper_level == 0 else 0
                        world.hud.notification('Wiper: %s' % ('ON' if self._wiper_level else 'OFF'), seconds=2.0)
                        # 연습 모드: 와이퍼 완료 표시 (현재 단계가 와이퍼일 때만)
                        if getattr(world, 'practice_mode', False):
                            if world.practice_step == 0:  # 0: Wiper
                                world._practice_wiper_done = True
                                print("✅ 연습: 와이퍼 완료")
                    elif event.key == K_j:
                        # 좌측 깜빡이 토글 (Sub1과 동일)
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
                        # 우측 깜빡이 토글 (Sub1과 동일)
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
        if jsButtons[11]:
            if not self._l3_button_prev:
                self._wiper_level = 0 if self._wiper_level == 1 else 1
                message = "Wiper: ON" if self._wiper_level else "Wiper: OFF"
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

        if jsButtons[6]:
            if not self._r2_was_pressed:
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

        # 시작 전/후 제어
        if not self._world.scenario_started:
            # 시작 전엔 차량을 고정
            self._control.brake = max(raw_brake, 0.25)
            self._control.throttle = 0.0
        else:
            # 시작 후에는 조이스틱 입력을 직접 사용
            self._control.brake = raw_brake
            self._control.throttle = raw_throttle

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
# -- BigWiperHUD ---------------------------------------------------------------
# ==============================================================================


class BigWiperHUD:
    def __init__(self, display_width, display_height):
        # 큰 폰트로 설정 (막대기 크게 보이게)
        font_name = 'courier' if os.name == 'nt' else 'mono'
        fonts = [x for x in pygame.font.get_fonts() if font_name in x]
        default_font = 'ubuntumono'
        mono = default_font if default_font in fonts else fonts[0]
        mono = pygame.font.match_font(mono)
        self.font = pygame.font.Font(mono, 40)  # 중간 폰트 크기 (대각선 배열에 적합)

        self.display_width = display_width
        self.display_height = display_height

        # 와이퍼 설정
        self.num_bars = 20       # I 개수
        self.spacing = 30        # 문자 간격 (px)
        self.is_active = False
        self.start_time = 0
        self.duration = 3.0

        # 피벗 (왼쪽 아래 모서리)
        self.pivot_x = 100
        self.pivot_y = display_height - 100

        # 회전 각도
        self.angle = -math.pi/4  # 초기 각도 (↗ 대각선)
        self.angular_speed = 1.0
        self.swing_direction = -1
        self.swing_count = 0
        self.max_swings = 3

    def activate(self, duration=3.0):
        """와이퍼 오버레이 활성화"""
        import math
        self.is_active = True
        self.start_time = time.time()
        self.duration = duration
        self.angle = -math.pi/4   # ↗ 방향 시작
        self.swing_direction = -1
        self.swing_count = 0
        print("🧹 직선 와이퍼 오버레이 활성화! (IIIIIIII가 직선으로 회전)")

    def update_and_render(self, display):
        """직선 와이퍼 오버레이 업데이트 및 렌더링 (비활성화됨)"""
        # I자 텍스트 와이퍼 표시 비활성화
        return
        if not hasattr(self, '_debug_printed'):
            print(f"🧹 직선 와이퍼 디버깅: 피벗({self.pivot_x}, {self.pivot_y})")
            print(f"🧹 화면 크기: {self.display_width}x{self.display_height}")
            print(f"🧹 현재 각도: {math.degrees(self.angle):.1f}도")
            print(f"🧹 보이는 I 개수: {visible_count}/{self.num_bars}")
            self._debug_printed = True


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

        # === Sub3 오버레이/배너/상태바 기능 추가 ===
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

        # 상단 내비 배너
        self._font_turn = pygame.font.SysFont("verdana", 48, bold=True)

        # === 상단 배너 잔상(hold) 상태 ===
        self._banner_hold_until = 0.0
        self._banner_hold_text  = ''

        # === 와이퍼 오버레이 시스템 ===
        self.big_wiper = BigWiperHUD(width, height)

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
        t = world.player.get_transform()
        # ─ Read player's blinker state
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
        v = world.player.get_velocity()
        c = world.player.get_control()
        heading = 'N' if abs(t.rotation.yaw) < 89.5 else ''
        heading += 'S' if abs(t.rotation.yaw) > 90.5 else ''
        heading += 'E' if 179.5 > t.rotation.yaw > 0.5 else ''
        heading += 'W' if -0.5 > t.rotation.yaw > -179.5 else ''
        colhist = world.collision_sensor.get_collision_history()
        collision = [colhist[x + self.frame - 200] for x in range(0, 200)]
        max_col = max(1.0, max(collision))
        collision = [x / max_col for x in collision]
        vehicles = world.world.get_actors().filter('vehicle.*')
        self._info_text = [
            'Server:  % 16.0f FPS' % self.server_fps,
            'Client:  % 16.0f FPS' % clock.get_fps(),
            '',
            'Vehicle: % 20s' % get_actor_display_name(world.player, truncate=20),
            'Map:     % 20s' % world.world.get_map().name.split('/')[-1],
            'Simulation time: % 12s' % datetime.timedelta(seconds=int(self.simulation_time)),
            '',
            'Speed:   % 15.0f km/h' % (3.6 * math.sqrt(v.x**2 + v.y**2 + v.z**2)),
            'Location: (%7.1f, %7.1f, %4.1f)' % (t.location.x, t.location.y, t.location.z),
            '']

        if hasattr(world, 'current_route_index') and hasattr(world, 'route') and world.route and world.current_route_index < len(world.route):
            self._info_text.append(f'Direction: {world.nav_direction}')
            self._info_text.append(f'Nav: {world.nav_waypoint_info} | Distance: {world.nav_distance:.1f} m')
        elif hasattr(world, 'nav_direction'):
            self._info_text.append(f'Direction: {world.nav_direction}')
            self._info_text.append('Nav: Setting up route...')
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
        self._info_text += [
            '',
            'Number of vehicles: % 8d' % len(vehicles)]

        # AI 차량 수 표시
        if hasattr(world, 'ai_vehicles'):
            self._info_text.append('AI vehicles: % 8d' % len(world.ai_vehicles))
        if hasattr(world, 'specific_vehicles'):
            self._info_text.append('Special vehicles: % 8d' % len(world.specific_vehicles))

        # --- Blinkers (LEFT/RIGHT/HAZARD) 계산 & 토글 애니메이션 ---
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

        if self._blinker_left and self._blinker_right:
            text = 'Indicator: HAZARD ' + ('◀▶' if self._blink_visible else '  ')
        elif self._blinker_left:
            text = 'Indicator: LEFT  ' + ('◀◀' if self._blink_visible else '  ')
        elif self._blinker_right:
            text = 'Indicator: RIGHT ' + ('▶▶' if self._blink_visible else '  ')
        else:
            text = 'Indicator: OFF'
        self._info_text.append(text)

        # 와이퍼 상태 (아이콘으로 표시하므로 텍스트 제거)
        # lvl = getattr(getattr(world, 'controller', None), '_wiper_level', 0)
        # self._info_text.append(f'Wiper: {"ON" if lvl else "OFF"}')

        # === 하단 상태바 값 캐싱 ===
        try:
            v = world.player.get_velocity()
            self._status_speed_kph = 3.6 * (v.x*v.x + v.y*v.y + v.z*v.z) ** 0.5
        except Exception:
            self._status_speed_kph = 0.0
        try:
            # 강제 속도 제한 사용
            self._status_speed_limit = float(world.get_forced_speed_limit())
        except Exception:
            self._status_speed_limit = 0.0
        self._status_nav = getattr(world, 'nav_direction', 'Continue') or 'Continue'
        self._status_next_text = getattr(world, 'nav_next_text', self._status_nav) or 'Continue'

    def toggle_info(self):
        self._show_info = not self._show_info

    def notification(self, text, seconds=2.0):
        self._notifications.set_text(text, seconds=seconds)

    def error(self, text):
        self._notifications.set_text('Error: %s' % text, (255, 0, 0))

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
                            rect = pygame.Rect((bar_h_offset + f * (bar_width - 6), v_offset + 8), (f * bar_width, 6))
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

        # === 하단 상태바 ===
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

    def render_turn_banner(self, display, world):
        """Sub3 방식: 상단 턴/차선변경 배너 렌더링 (모든 길 안내 표시)"""
        try:
            txt = getattr(world, 'nav_direction', '') or ''
            low = txt.lower()
            now = time.time()

            # Sub3 방식: 길 안내 텍스트 설정 (좌/우가 아니어도 표시)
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

    # === 중앙 오버레이 API ===
    def show_center_overlay(self, text, dim_alpha=160):
        self._center_text = text
        self._center_dim_alpha = int(dim_alpha)
        self._center_overlay_active = True

    def hide_center_overlay(self):
        self._center_overlay_active = False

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

            # 와이퍼 텍스트 위치 (화면 하단에서 350px 위)
            text_x = 20  # HUD 좌측 패널 시작점
            text_y = display.get_height() - 350  # 화면 하단에서 350px 위

            # "Wiper:" 텍스트 표시
            font = pygame.font.Font(None, 24)
            wiper_text = font.render("Wiper:", True, (255, 255, 255))
            display.blit(wiper_text, (text_x, text_y))

            # 와이퍼 아이콘 위치 (텍스트 아래, 화면 하단에서 350px 위)
            icon_x = 110  # HUD 좌측 패널 중앙
            icon_y = display.get_height() - 310  # 화면 하단에서 310px 위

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
        """HUD에 깜빡이 아이콘 렌더링 (좌측/우측 화살표) - 디버깅 버전"""
        try:
            # 안전한 깜빡이 상태 확인
            if not world or not hasattr(world, 'player') or not world.player:
                return

            try:
                current_lights = world.player.get_light_state()
                left_blinker = bool(current_lights & carla.VehicleLightState.LeftBlinker)
                right_blinker = bool(current_lights & carla.VehicleLightState.RightBlinker)
            except Exception as e:
                left_blinker = False
                right_blinker = False

            # 깜빡임 효과
            if not hasattr(self, '_blinker_blink_last'):
                self._blinker_blink_last = time.time()
                self._blinker_icon_visible = True

            now = time.time()
            if now - self._blinker_blink_last > 0.5:  # 0.5초 간격으로 깜빡임
                self._blinker_icon_visible = not self._blinker_icon_visible
                self._blinker_blink_last = now

            if not self._blinker_icon_visible:
                return  # 깜빡이 꺼진 상태에서는 표시하지 않음

            # 화살표 색상 (초록색)
            arrow_color = (0, 255, 0)  # 밝은 초록색
            arrow_size = 30

            # 좌측 깜빡이 아이콘 (화면 좌측 중앙)
            if left_blinker:
                left_x = 50
                left_y = display.get_height() // 2  # 화면 중앙 높이
                self._draw_arrow(display, left_x, left_y, arrow_size, arrow_color, "left")

            # 우측 깜빡이 아이콘 (화면 우측 중앙)
            if right_blinker:
                right_x = display.get_width() - 50
                right_y = display.get_height() // 2  # 화면 중앙 높이
                self._draw_arrow(display, right_x, right_y, arrow_size, arrow_color, "right")

        except Exception as e:
            # 오류 발생 시 조용히 무시 (프로그램 중단 방지)
            pass

    def _draw_arrow(self, display, x, y, size, color, direction):
        """화살표 그리기"""
        try:
            import math

            # 화살표 배경 (둥근 원)
            bg_radius = size // 2 + 5
            bg_surface = pygame.Surface((bg_radius * 2, bg_radius * 2), pygame.SRCALPHA)
            pygame.draw.circle(bg_surface, (0, 0, 0, 120), (bg_radius, bg_radius), bg_radius)
            display.blit(bg_surface, (x - bg_radius, y - bg_radius))

            # 화살표 그리기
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
        except Exception as e:
            # 오류 발생 시 조용히 무시
            pass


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

        # 기존 HUD 알림(유지)
        lane_types_set = set(x.type for x in event.crossed_lane_markings)
        text = ['%r' % str(x).split()[-1] for x in lane_types_set]
        self.hud.notification('Crossed line %s' % ' and '.join(text))

        # 안전 가드
        parent = getattr(self, "_parent", None)
        if not parent or (hasattr(parent, "is_alive") and not parent.is_alive):
            return
        try:
            world = parent.get_world()
        except Exception:
            return

        # 상세 타입/색상 수집
        types, colors = [], []
        for m in event.crossed_lane_markings:
            t = getattr(m.type, "name", str(m.type))
            c = getattr(getattr(m, "color", None), "name", "")
            types.append(t)
            if c:
                colors.append(c)

        # 이벤트 시각
        try:
            tsec = world.get_snapshot().timestamp.elapsed_seconds
        except Exception:
            tsec = 0.0

        # --- 여기부터 강화된 큐 탐색(세계 → 부모세계 → 글로벌) ---
        q = None
        q = getattr(world, "_lane_inv_queue", None)
        if q is None:
            try:
                parent_world = parent.get_world()
                if parent_world != world:
                    q = getattr(parent_world, "_lane_inv_queue", None)
            except Exception:
                pass
        if q is None:
            try:
                import sys
                mm = sys.modules.get('__main__')
                if mm and hasattr(mm, 'world') and hasattr(mm.world, '_lane_inv_queue'):
                    q = mm.world._lane_inv_queue
            except Exception:
                pass

        if q is not None:
            try:
                q.append((tsec, types, colors))
            except Exception:
                pass

        # 래치 상태(0.5s 기본) 저장 → 로거가 타이밍 놓쳐도 1회 기록됨
        latch = float(os.getenv("LANE_INV_LATCH", "0.5"))
        if not hasattr(world, 'lane_state'):
            world.lane_state = {}
        mark_names = [getattr(m.type, "name", str(m.type)) for m in event.crossed_lane_markings]
        world.lane_state.update({
            'markings': '|'.join(mark_names),
            'types': types, 'colors': colors, 'tsec': tsec,
            'latch_until': tsec + latch, 'dirty': True
        })

        # (선택) 글로벌 world에도 미러링해서 래치 경로까지 확실히 보이도록
        try:
            import sys
            mm = sys.modules.get('__main__')
            if mm and getattr(mm, 'world', None) is not world:
                setattr(mm.world, 'lane_state', world.lane_state)
        except Exception:
            pass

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

        display = pygame.display.set_mode(
            (0,0), pygame.FULLSCREEN)
        args.width, args.height = pygame.display.get_surface().get_size()

        hud = HUD(args.width, args.height)
        world = World(client.get_world(), hud, args, client)

        controller = DualControl(world, args.autopilot)
        world.controller = controller  # 컨트롤러를 월드에 연결 (로깅용)

        clock = pygame.time.Clock()
        # Adjust FPS based on quality setting
        target_fps = 20 if args.quality == 'low' else 60
        while True:
            clock.tick_busy_loop(target_fps)
            if controller.parse_events(world, clock):
                return

            # === 연습 모드 처리 ===
            if getattr(world, 'practice_mode', False):
                # 연습 모드 진행 (차량 고정은 tick()에서 처리)
                world.check_practice_input()

            # === 시작 카운트다운 처리 ===
            noww = time.time()
            if world.await_start and not world.scenario_started and not getattr(world, 'practice_mode', False):
                if world._start_count > 0 and noww >= world._start_next_wall:
                    world._start_count -= 1
                    if world._start_count > 0:
                        world.hud.show_center_overlay(f"Scenario will start in {world._start_count}", 180)
                        world._start_next_wall = noww + 1.0
                    elif world._start_count == 0:
                        world.hud.show_center_overlay("Scenario will start.\nPress O (Circle) or Button 2 (Camera) to start.\n(Keyboard: Enter/Space)", 180)
                        world._start_count = -1

            world.tick(clock)
            world.render(display)
            pygame.display.flip()

            # === 종료 요청 시 빠져나오기 ===
            if getattr(world, "request_quit", False):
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
