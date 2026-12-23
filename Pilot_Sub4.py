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


import argparse
import collections
import datetime
import logging
import math
import carla

from carla import ColorConverter as cc

import random
import re
import weakref
import time

# 로깅 설정
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('carla_scenario.log')
    ]
)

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
    from pygame.locals import K_m
    from pygame.locals import K_p
    from pygame.locals import K_q
    from pygame.locals import K_r
    from pygame.locals import K_s
    from pygame.locals import K_w, K_l, K_j, K_RETURN, K_o, K_2
    # Sub3 방식: agents 모듈 import 추가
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
    def __init__(self, carla_world, hud, actor_filter):
        self.world = carla_world
        self.hud = hud
        self.player = None
        self.collision_sensor = None
        self.lane_invasion_sensor = None
        self.gnss_sensor = None
        self.camera_manager = None
        self._weather_presets = find_weather_presets()
        self._weather_index = 0
        self._actor_filter = actor_filter

        # Sub-Scenario 4 내비게이션 변수들 (신규 시나리오 단계 기반)
        self._setup_scenario_steps()
        self.current_step_index = 0
        self.scenario_timer = 0
        self.elapsed_seconds = 0.0  # 초 단위 타이머
        self._pending_stop = None
        self._weather_state = 'cloudy'
        self._step_last_announced = -1
        self._traffic_light_release_time = None
        self._traffic_light_release_target = None
        self._scenario_traffic_light = None
        self._traffic_light_triggered = False
        self._traffic_light_step_index = None
        self._traffic_light_hold_duration = 4.0
        self._scenario_light_group_ids = set()
        self._always_green_light_ids = set()
        self._always_green_targets = [
            {"location": carla.Location(x=24.4, y=195.0, z=0.0), "radius": 45.0}
        ]
        self._delayed_green_targets = [
            {"location": carla.Location(x=39.9, y=2.2, z=0.0), "radius": 40.0, "delay": 5.0}
        ]
        self._delayed_green_releases = []
        self._delayed_green_step_trigger = None

        # === Sub3 방식: 위치 기반 비 트리거 (50m 이내 접근 시) ===
        self.rain_started = False
        self.rain_stopped = False
        self.rain_trigger_location = carla.Location(x=24.3, y=174.2, z=0.0)  # 비 시작 위치
        self.rain_trigger_radius = 50.0  # 50m 이내 접근 시 트리거
        self.rain_stop_location = carla.Location(x=96.4, y=-49.1, z=0.0)  # 비 그침 위치
        self.rain_stop_radius = 50.0  # 50m 이내 접근 시 트리거

        self._step_progress = {'entered': False, 'closest': float('inf')}

        # 신호등 제어 상태 (Sub1/Sub2/Sub3 방식)
        self._traffic_light_controlled = False
        self._controlled_lights = []
        self._traffic_light_green_timer = None

        # Sub3 방식: 신호등 타이밍 설정
        self.light_green = 8.0   # 초록불 8초
        self.light_yellow = 2.0  # 노란불 2초
        self.light_red = 2.0     # 빨간불 2초 (짧게)
        self._tl_last = {}  # {light.id: (state, changed_at)}

        # === 시나리오 시작/종료 상태 (Sub1과 동일) ===
        self.await_start = True
        self.scenario_started = False
        self.await_exit = False
        self.request_quit = False
        self._arrived_flag = False  # 목적지 도달 플래그
        self._scenario_start_time = None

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

        # === 속도 제한 설정 (Sub1과 동일 - 실제 속도 제한 사용) ===
        # Sub1처럼 실제 속도 제한을 사용 (강제 설정 없음)

        # === 깜빡이/와이퍼 상태 (Sub2/Sub3와 동일) ===
        self.indicator_status = "OFF"
        self._wiper_level = 0

        # 보행자 관련 변수 추가 (Town05 기준)
        self.pedestrian_spawn_location = carla.Location(x=20.0, y=55.0, z=1.0)  # 차량 진행 방향 앞쪽으로 조정
        self.pedestrian_spawned = False
        self.pedestrian_spawn_distance = 25.0  # 25m 앞에서 미리 스폰

        # 오토바이 관련 변수 추가
        self.motorcycle = None
        self.motorcycle_spawned = False
        self.motorcycle_spawn_location = carla.Location(x=99.4, y=-40.0, z=0.5)  # 차량 앞쪽
        self.motorcycle_spawn_distance = 50.0  # 50m 앞에서 미리 스폰
        self.motorcycle_start_distance = 25.0  # 25m 이내일 때 움직임 시작
        self.motorcycle_brake_timer = None  # 급정거 타이머

        # ☀️ 초기 날씨: 맑음
        self.world.set_weather(carla.WeatherParameters.ClearNoon)

        self.restart()
        self.world.on_tick(hud.on_world_tick)

        # 연습 모드 중에는 HUD 시간 정지
        self.hud._freeze_time = True  # 연습 모드 시작 시 시간 정지

        # 연습 모드 초기 메시지 표시
        self.show_practice_instruction()

        # Sub3 방식: 신호등 초기 설정
        self.setup_traffic_lights()

        # === Sub3 방식: CSV 로깅 시스템 변수 초기화 ===
        self.log_enabled = False
        self.csv_file = None
        self.csv_writer = None

        # 15 Hz 리샘플러/버퍼 상태 (Sub3와 동일)
        self._sample_dt = 1.0 / 15.0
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

        # 고정 위치에 스폰 (시나리오 시작점)
        fixed_spawn = carla.Transform(
            carla.Location(x=self.scenario_steps[0]['location'].x,
                           y=self.scenario_steps[0]['location'].y,
                           z=1.5),
            carla.Rotation(yaw=0.0)
        )
        self.player = self.world.try_spawn_actor(blueprint, fixed_spawn)

        if self.player is None:
            print("고정 좌표에 스폰 실패 → 랜덤 위치로 시도")
            spawn_points = self.world.get_map().get_spawn_points()
            for sp in spawn_points:
                self.player = self.world.try_spawn_actor(blueprint, sp)
                if self.player is not None:
                    break
        # Sub3 방식: 플레이어 스폰 직후, 센서 생성 이전 - 차선 침범 큐 초기화
        from collections import deque
        self._lane_inv_queue = deque()
        # 월드 객체에 큐를 여러 방법으로 연결
        setattr(self.world, "_lane_inv_queue", self._lane_inv_queue)
        self.world._lane_inv_queue = self._lane_inv_queue
        self._last_lane_log_ts = -1.0

        # Set up the sensors.
        self.collision_sensor = CollisionSensor(self.player, self.hud)
        self.lane_invasion_sensor = LaneInvasionSensor(self.player, self.hud)
        self.gnss_sensor = GnssSensor(self.player)
        self.camera_manager = CameraManager(self.player, self.hud)
        self.camera_manager.transform_index = cam_pos_index
        self.camera_manager.set_sensor(cam_index, notify=False)
        actor_type = get_actor_display_name(self.player)
        self.hud.notification(actor_type)

        # ▶ 제동 토크 상향: 기본 대비 ~1.6배 (Sub2와 동일)
        try:
            phys = self.player.get_physics_control()
            for w in phys.wheels:
                w.max_brake_torque = w.max_brake_torque * 1.6
                w.max_handbrake_torque = w.max_handbrake_torque * 1.2
            self.player.apply_physics_control(phys)
            print(f"[BrakeTune] max_brake_torque boosted.")
        except Exception as e:
            print(f"[BrakeTune] physics control failed: {e}")

        # 내비게이션 설정
        self.setup_navigation()

        # Sub3 방식: 신호등 설정
        self.setup_traffic_lights()

        # Always green 신호등 초기화 (Segment 4, 5 등)
        self._initialize_always_green_lights()

        # 신호등 제어 플래그 리셋
        self._traffic_light_controlled = False
        self._controlled_lights = []
        if hasattr(self, '_traffic_light_green_timer'):
            delattr(self, '_traffic_light_green_timer')

        # 비 상태 리셋 (Sub3 방식)
        self.rain_started = False
        self.rain_stopped = False

        # Force switch 플래그 리셋
        if hasattr(self, '_force_switched_steps'):
            self._force_switched_steps = set()

    def get_forced_speed_limit(self):
        """시나리오 단계에서 지정한 속도 제한 반환"""
        try:
            limit = float(getattr(self, '_dynamic_speed_limit', self.player.get_speed_limit()))
            # === 제한 속도 30km/h를 60km/h로 변환 ===
            if limit and abs(limit - 30.0) < 1.0:  # 30km/h (±1 오차 허용)
                limit = 60.0
            return limit
        except Exception as e:
            logging.warning(f"Speed limit query failed: {e}")
            return 0.0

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
        # 🎯 Sub-Scenario 4 내비게이션 관리
        self.manage_scenario_4()

    def render(self, display):
        self.camera_manager.render(display)
        self.hud.render(display, self)

    def manage_scenario_4(self):
        """Sub-Scenario 4 관리 - 단계 기반 로직"""
        if not self._is_scenario_ready():
            return

        try:
            player_location = self.player.get_location()
            self._update_scenario_timer()

            # 현재 단계 안내 업데이트
            self._update_navigation_overlay(player_location)

            # Sub3 방식: 신호등 제어 (간단하고 효과적)
            self._control_traffic_lights(player_location)

            # 신호등 자동 해제 타이머 처리
            if self._traffic_light_release_time and time.time() >= self._traffic_light_release_time:
                target_state = self._traffic_light_release_target or 'green'
                self._set_traffic_light_state(target_state, freeze=False)
                self._traffic_light_release_time = None
                self._traffic_light_release_target = None

            # 정지 상태 관리
            if self._pending_stop:
                end_time = self._pending_stop.get('end_time')
                if end_time is None:
                    self._pending_stop['end_time'] = time.time() + self._pending_stop['duration']
                    self.hud.notification(self._pending_stop['message'], seconds=2.0)
                else:
                    if time.time() < end_time:
                        # 안내를 위해 브레이크 유지 요청 메시지를 반복
                        pass
                    else:
                        self.hud.notification("Stop complete. Proceed when safe.", seconds=3.0)
                        self._pending_stop = None

            # 오토바이 제어 (Sub3 자전거 로직 참고)
            self._manage_motorcycle()

            # Sub3 방식: 위치 기반 비 트리거 체크 (50m 이내)
            self._check_rain_triggers(player_location)

            # Sub3 방식: 위치 기반 오토바이 스폰 체크 (50m 이내)
            self._check_motorcycle_spawn(player_location)

            # Sub3 방식: 신호등 지속 업데이트 (매 프레임)
            self.update_traffic_lights()

            # Always green 신호등 강제 유지 (매 프레임)
            self._enforce_scenario_light_green()

            # === Sub3 방식: CSV 로깅 시스템 ===
            self._log_scenario_data()

            # 단계 완료 확인
            if self.current_step_index >= len(self.scenario_steps):
                if not self.await_exit:
                    self.await_exit = True
                    self.hud.show_center_overlay("Scenario finished.\nPress O (Circle) to exit.", dim_alpha=180)
                return

            # 0-1. force_switch_radius 체크: 특정 waypoint 50m 이내 접근 시 강제 전환
            forced_switch = self._check_force_switch_waypoints(player_location)
            if forced_switch is not None:
                logging.info(f"🎯 강제 전환! Segment {forced_switch}로 이동 (force_switch_radius)")
                self.current_step_index = forced_switch
                self._reset_step_progress()
                self._apply_step_entry_actions(self.scenario_steps[forced_switch])
                self._announce_current_step()
                return

            current_step = self.scenario_steps[self.current_step_index]
            distance_to_step = player_location.distance(current_step['location'])

            # 0. 거리가 500m 이상이면 고속도로 구간을 건너뛰지 못한 것 → 가장 가까운 waypoint로 점프
            if distance_to_step > 500.0:
                logging.warning(f"⚠️ Segment {self.current_step_index} 너무 멀리 떨어짐 (거리: {distance_to_step:.1f}m)")
                # 현재 위치에서 가장 가까운 waypoint 찾기
                closest_index = self._find_closest_waypoint(player_location)
                if closest_index != self.current_step_index:
                    logging.info(f"🎯 가장 가까운 Segment {closest_index}로 점프! (거리: {player_location.distance(self.scenario_steps[closest_index]['location']):.1f}m)")
                    self.current_step_index = closest_index
                    self._reset_step_progress()
                    self._apply_step_entry_actions(self.scenario_steps[closest_index])
                    self._announce_current_step()
                return

            # 1. 뒤쪽에 있는 waypoint 자동 스킵 (이미 지나친 경우)
            # 단, no_auto_skip 플래그가 있는 waypoint는 스킵하지 않음 (고속도로 구간 등)
            if not current_step.get('no_auto_skip', False):
                if self._is_waypoint_behind(player_location, current_step['location'], distance_to_step):
                    logging.info(f"⏭️ Segment {self.current_step_index} 이미 지나침 (뒤쪽) - 자동 스킵")
                    self._advance_to_next_step(current_step)
                    return

            # 2. 50m 진입 → 50m 이상 멀어짐 감지
            if self._track_step_progress(distance_to_step, current_step):
                self._advance_to_next_step(current_step)
                return

            # 3. 직접 통과 감지: 가까이 접근하면 즉시 완료
            # 고속도로 구간(no_auto_skip)은 더 넓은 범위에서 감지
            if current_step.get('no_auto_skip', False):
                # 고속도로: 50m 이내 접근 시 통과 (빠른 속도 고려)
                direct_pass_distance = current_step.get('trigger_distance', 50.0)
            else:
                # 일반 구간: 15m 이내
                direct_pass_distance = current_step.get('trigger_distance', 15.0)

            if distance_to_step <= direct_pass_distance:
                logging.info(f"✅ Segment {self.current_step_index} 직접 통과 (거리: {distance_to_step:.1f}m)")
                self._advance_to_next_step(current_step)
                return

        except Exception as e:
            self._handle_scenario_error(e)

    def _track_step_progress(self, distance_to_step, step):
        """엄격한 스킵: 50m 이하 진입 → 50m 이상 멀어져야만 통과"""
        if step is None or step.get('stop_duration'):
            return False

        progress = getattr(self, '_step_progress', None)
        if not progress or progress.get('step_index') != self.current_step_index:
            self._reset_step_progress()
            progress = self._step_progress

        # 엄격한 기준: 50m 이하 진입만 감지
        enter_distance = 50.0
        exit_distance = 50.0

        # 50m 이하 진입 감지
        if distance_to_step <= enter_distance:
            if not progress['entered']:
                progress['entered'] = True
                progress['step_index'] = self.current_step_index
                logging.info(f"🎯 Segment {self.current_step_index}에 50m 이하 진입 (거리: {distance_to_step:.1f}m)")

            # 가장 가까운 거리 업데이트
            if distance_to_step < progress.get('closest', float('inf')):
                progress['closest'] = distance_to_step

            return False

        # 진입 후 멀어짐 감지: 오직 50m 이상 멀어져야만 통과
        if progress['entered']:
            if distance_to_step > exit_distance:
                closest = progress.get('closest', float('inf'))
                logging.info(f"✅ Segment {self.current_step_index} 통과: 50m 이하({closest:.1f}m) 진입 → 50m 이상({distance_to_step:.1f}m) 멀어짐")
                return True

        return False

    def _advance_to_next_step(self, step):
        self._execute_step_actions(step)
        self.current_step_index += 1
        self._reset_step_progress()

        # 신호등 제어 플래그 리셋 (다음 단계에서 다시 제어 가능하도록)
        if hasattr(self, '_traffic_light_controlled'):
            delattr(self, '_traffic_light_controlled')

        if self.current_step_index < len(self.scenario_steps):
            # Update navigation to reflect the next step immediately
            next_step = self.scenario_steps[self.current_step_index]
            self.nav_direction = next_step.get('nav', '') or 'Continue'
            self.nav_waypoint_info = f"{self.current_step_index + 1:02d}/{len(self.scenario_steps):02d}"
            self.nav_next_text = next_step.get('instruction', '') or ''
            self._apply_step_entry_actions(next_step)
            self._announce_current_step()
        else:
            self._finalize_scenario()

    def _is_scenario_ready(self):
        """시나리오 실행 준비 상태 확인"""
        return self.scenario_started and self.player and self.player.is_alive

    def _update_scenario_timer(self):
        """시나리오 타이머 업데이트 (초 단위)"""
        self.scenario_timer += 1
        # 프레임 기반을 초 단위로 변환 (60 FPS 가정)
        self.elapsed_seconds = self.scenario_timer / 60.0

    def _handle_scenario_error(self, error):
        """시나리오 오류 처리"""
        logging.error(f"시나리오 관리 중 오류: {error}")
        self.hud.error(f"시나리오 오류: {str(error)}")

    def setup_navigation(self):
        """시나리오 단계 기반 내비게이션 초기화"""
        if not self.scenario_steps:
            self.destination_set = False
            return

        self.destination_set = True
        self.nav_distance = 0.0
        self.nav_direction = ''
        total = len(self.scenario_steps)
        self.nav_waypoint_info = f"00/{total:02d}"
        self.nav_next_text = ''
        self.nav_next_distance = 0.0
        self.route = []
        self.current_route_index = 0
        self.hud.notification('Scenario route loaded.', seconds=2.0)

    def update_navigation(self):
        """Legacy hook (no-op)."""
        return

    def update_navigation_hud(self):
        """Legacy hook (no-op)."""
        return

    def spawn_and_move_pedestrian(self, spawn_location, target_location, speed=1.4):
        """spawn_npc.py의 개선된 로직을 활용한 보행자 생성 및 이동 함수"""
        try:
            print(f"🚶 보행자 생성 시작...")
            print(f"📍 스폰 위치: {spawn_location}")
            print(f"🎯 목표 위치: {target_location}")

            # 1. NavMesh에 포함된 Waypoint 찾기 (보행자용)
            map = self.world.get_map()
            waypoint = map.get_waypoint(spawn_location, project_to_road=True, lane_type=carla.LaneType.Sidewalk)

            if not waypoint:
                print("❌ 주어진 위치 근처에 보행자용 NavMesh가 없음!")
                print("🔍 일반 waypoint로 재시도...")
                waypoint = map.get_waypoint(spawn_location, project_to_road=True)
                if not waypoint:
                    print("❌ 일반 waypoint도 찾을 수 없음!")
                    return None, None
                else:
                    print(f"✅ 일반 waypoint 찾음: {waypoint.transform.location}")
            else:
                print(f"✅ 보행자용 waypoint 찾음: {waypoint.transform.location}")

            # 2. 보행자 및 컨트롤러 블루프린트
            walker_bps = self.world.get_blueprint_library().filter('walker.pedestrian.*')
            controller_bp = self.world.get_blueprint_library().find('controller.ai.walker')

            print(f"👥 사용 가능한 보행자 블루프린트: {len(walker_bps)}개")
            if len(walker_bps) == 0:
                print("❌ 보행자 블루프린트를 찾을 수 없음!")
                return None, None

            if not controller_bp:
                print("❌ 보행자 컨트롤러 블루프린트를 찾을 수 없음!")
                return None, None
            else:
                print("✅ 컨트롤러 블루프린트 찾음")

            # 3. 보행자 스폰 (다중 높이 시도)
            walker_bp = random.choice(walker_bps)
            print(f"🎭 선택된 보행자: {walker_bp.id}")

            spawn_point = waypoint.transform
            spawn_location_actual = spawn_point.location

            # 여러 높이에서 스폰 시도
            walker = None
            for z_offset in [0.0, 1.0, 2.0, 0.5]:
                test_spawn_point = carla.Transform(
                    carla.Location(spawn_location_actual.x, spawn_location_actual.y, spawn_location_actual.z + z_offset),
                    spawn_point.rotation
                )
                print(f"📍 시도 위치: {test_spawn_point.location}")

                walker = self.world.try_spawn_actor(walker_bp, test_spawn_point)
                if walker:
                    print(f"✅ 보행자 생성 성공! 높이: +{z_offset}m")
                    break
                else:
                    print(f"❌ 높이 +{z_offset}m에서 실패")

            if not walker:
                print("❌ 보행자 생성 실패 - 모든 높이에서 시도했지만 실패")
                return None, None

            # 4. 컨트롤러 생성 및 설정
            controller = self.world.try_spawn_actor(controller_bp, carla.Transform(), attach_to=walker)
            if not controller:
                print("❌ 컨트롤러 생성 실패")
                walker.destroy()
                return None, None

            print(f"✅ 보행자 ID: {walker.id}, 컨트롤러 ID: {controller.id}")
            print(f"📍 실제 위치: {walker.get_location()}")

            # 5. 컨트롤러 시작 및 이동 명령
            controller.start()
            controller.set_max_speed(speed)
            print(f"🎯 컨트롤러 시작됨 (속도: {speed} m/s)")

            # 목표 위치로 이동
            controller.go_to_location(target_location)
            print(f"🚶 이동 시작 → {target_location}")

            # 즉시 상태 확인
            time.sleep(0.1)  # 잠시 대기
            current_velocity = walker.get_velocity()
            current_speed = math.sqrt(current_velocity.x**2 + current_velocity.y**2 + current_velocity.z**2)
            print(f"📊 초기 속도 확인: {current_speed:.2f} m/s")

            if current_speed < 0.1:
                print("⚠️ 보행자가 움직이지 않음 - 추가 디버깅 필요")
                # 목표 위치 재확인
                print(f"🎯 목표 위치 재확인: {target_location}")
                # 다시 이동 명령 전송
                controller.go_to_location(target_location)
                print("🔄 이동 명령 재전송")

            return walker, controller

        except Exception as e:
            print(f"❌ 보행자 생성 중 오류: {e}")
            import traceback
            traceback.print_exc()
            return None, None

    def spawn_child_pedestrian(self):
        """어린이 보행자 생성 - 헬퍼 함수 활용"""
        try:
            logging.info("어린이 보행자 스폰 시작...")

            # 플레이어 차량 앞쪽 25m 지점에서 스폰
            player_location = self.player.get_location()
            player_rotation = self.player.get_transform().rotation
            forward_vector = player_rotation.get_forward_vector()

            spawn_location = carla.Location(
                x=player_location.x + forward_vector.x * 25.0,
                y=player_location.y + forward_vector.y * 25.0,
                z=player_location.z
            )

            # 목표 위치: 차량이 지나갈 도로 쪽으로 이동
            road_waypoint = self.world.get_map().get_waypoint(
                player_location,
                project_to_road=True,
                lane_type=carla.LaneType.Driving
            )

            if road_waypoint:
                target_location = road_waypoint.transform.location
                target_location.z = 0.0
            else:
                # 대안: 플레이어 앞쪽 10m
                target_location = carla.Location(
                    x=player_location.x + forward_vector.x * 10.0,
                    y=player_location.y + forward_vector.y * 10.0,
                    z=0.0
                )

            # 헬퍼 함수로 보행자 생성
            walker, controller = self._spawn_pedestrian(
                spawn_location=spawn_location,
                target_location=target_location,
                speed=1.4,
                bp_filter='walker.pedestrian.*'
            )

            if walker and controller:
                # 보행자 저장
                if not hasattr(self, 'child_walkers'):
                    self.child_walkers = []
                self.child_walkers.append((walker, controller))
                self.child_spawned = True

                self.hud.notification("👶 Child Pedestrian Appeared!", seconds=3.0)
                logging.info("Child Pedestrian Spawn Complete")
            else:
                logging.error("어린이 보행자 생성 실패")

        except Exception as e:
            self._handle_spawn_error(e, "어린이 보행자")

    def spawn_motorcycle(self):
        """오토바이 생성 - Sub3 자전거 로직 참고"""
        try:
            logging.info("🏍️ 오토바이 스폰 시작...")

            # 오토바이 블루프린트 찾기
            motorcycle_bp = self.world.get_blueprint_library().filter('vehicle.kawasaki.ninja')

            if not motorcycle_bp or len(motorcycle_bp) == 0:
                # 대안: 다른 오토바이 모델들 시도
                alt_bikes = ['vehicle.yamaha.yzf', 'vehicle.harley-davidson.low_rider']
                for bike_id in alt_bikes:
                    motorcycle_bp = self.world.get_blueprint_library().filter(bike_id)
                    if motorcycle_bp and len(motorcycle_bp) > 0:
                        break

            if not motorcycle_bp or len(motorcycle_bp) == 0:
                logging.error("오토바이 블루프린트를 찾을 수 없음")
                return False

            motorcycle_bp = motorcycle_bp[0]

            # 빨간색으로 설정
            if motorcycle_bp.has_attribute('color'):
                motorcycle_bp.set_attribute('color', '255,0,0')

            # 도로에 스냅
            wp = self.world.get_map().get_waypoint(self.motorcycle_spawn_location, project_to_road=True)
            loc = wp.transform.location + carla.Location(z=0.3)  # 약간 높이 조정
            yaw = wp.transform.rotation.yaw  # 차선 방향에 맞춤
            tf = carla.Transform(loc, carla.Rotation(yaw=yaw))

            self.motorcycle = self.world.try_spawn_actor(motorcycle_bp, tf)

            if self.motorcycle:
                logging.info(f"✅ 오토바이 생성 성공! 위치: ({loc.x:.1f}, {loc.y:.1f})")

                try:
                    # 초기에는 물리 끄고 고정 (몇 프레임 동안 - 떨어지는 것 방지)
                    self.motorcycle.set_simulate_physics(False)
                    self._motorcycle_arm_time = time.time() + 0.2  # 0.2초 후 물리 켜기

                    # 자율 주행 초기화 - 직진 주행
                    self.motorcycle_control = carla.VehicleControl()
                    self.motorcycle_control.throttle = 0.5  # 중간 속도
                    self.motorcycle_control.steer = 0.0  # 직진
                    self.motorcycle_control.hand_brake = False
                    self.motorcycle_control.gear = 1

                    # 급정거 타이머 설정 (15초 후 급정거)
                    self.motorcycle_brake_timer = time.time() + 15.0

                    self.hud.notification("🏍️ Motorcycle ahead!", seconds=3.0)
                    return True

                except RuntimeError as e:
                    logging.error(f"오토바이 설정 실패: {e}")
                    if self.motorcycle.is_alive:
                        self.motorcycle.destroy()
                    self.motorcycle = None
                    return False
            else:
                logging.error("오토바이 스폰 실패!")
                return False

        except Exception as e:
            self._handle_spawn_error(e, "오토바이")
            return False

    def _spawn_pedestrian(self, spawn_location, target_location, speed=1.4, bp_filter='walker.pedestrian.*'):
        """보행자 생성 헬퍼 함수"""
        try:
            # 블루프린트 가져오기
            blueprint_library = self.world.get_blueprint_library()
            walker_bps = blueprint_library.filter(bp_filter)
            walker_controller_bp = blueprint_library.find("controller.ai.walker")

            if len(walker_bps) == 0 or not walker_controller_bp:
                logging.error("보행자 또는 컨트롤러 블루프린트 없음")
                return None, None

            # 가장 가까운 waypoint 찾기 (보행자용)
            spawn_waypoint = self.world.get_map().get_waypoint(
                spawn_location,
                project_to_road=True,
                lane_type=carla.LaneType.Sidewalk
            )

            # Sidewalk waypoint가 없으면 일반 waypoint 사용
            if not spawn_waypoint:
                spawn_waypoint = self.world.get_map().get_waypoint(
                    spawn_location,
                    project_to_road=True
                )

            if not spawn_waypoint:
                logging.error("스폰 가능한 waypoint를 찾을 수 없음")
                return None, None

            # 보행자 스폰
            walker_bp = random.choice(walker_bps)
            spawn_transform = spawn_waypoint.transform
            spawn_transform.location.z += 0.5  # 높이 조정

            walker = self.world.try_spawn_actor(walker_bp, spawn_transform)
            if not walker:
                logging.error("보행자 스폰 실패")
                return None, None

            # 컨트롤러 스폰
            walker_controller = self.world.try_spawn_actor(
                walker_controller_bp,
                carla.Transform(),
                attach_to=walker
            )

            if not walker_controller:
                logging.error("컨트롤러 스폰 실패")
                walker.destroy()
                return None, None

            # 컨트롤러 초기화
            walker_controller.start()
            walker_controller.set_max_speed(speed)
            walker_controller.go_to_location(target_location)

            logging.info(f"보행자 생성 성공: ID {walker.id}, 목표 ({target_location.x:.1f}, {target_location.y:.1f})")
            return walker, walker_controller

        except Exception as e:
            self._handle_spawn_error(e, "보행자")
            return None, None

    def _handle_spawn_error(self, error, actor_type):
        """스폰 오류 처리"""
        logging.error(f"{actor_type} 스폰 오류: {error}")
        import traceback
        traceback.print_exc()

    def _manage_motorcycle(self):
        """오토바이 제어 - Sub3 자전거 로직 참고 (넘어지지 않고 급정거만)"""
        if not self.motorcycle or not self.motorcycle.is_alive:
            return

        try:
            # 스폰 후 0.2초 지나면 물리 켜고 즉시 출발
            if not getattr(self, '_motorcycle_armed', False):
                if time.time() >= getattr(self, '_motorcycle_arm_time', 0):
                    self.motorcycle.set_simulate_physics(True)
                    self._motorcycle_armed = True
                    logging.info("🏍️ 오토바이 물리 엔진 활성화 및 즉시 출발")

            # 물리 엔진 활성화되면 즉시 주행 시작 (거리 조건 제거)
            if getattr(self, '_motorcycle_armed', False):
                # 자동 주행 제어
                if hasattr(self, 'motorcycle_control'):
                    try:
                        # 급정거 타이머 확인
                        if hasattr(self, 'motorcycle_brake_timer') and time.time() > self.motorcycle_brake_timer:
                            if not getattr(self, '_motorcycle_braked', False):
                                # 급정거 실행
                                self.motorcycle_control.throttle = 0.0
                                self.motorcycle_control.brake = 1.0  # 최대 브레이크
                                self.motorcycle.apply_control(self.motorcycle_control)
                                self._motorcycle_braked = True
                                logging.info("🛑 오토바이 급정거!")
                                self.hud.notification("⚠️ Motorcycle sudden brake!", seconds=3.0)
                        else:
                            # 정상 주행 (즉시 시작)
                            self.motorcycle.apply_control(self.motorcycle_control)
                    except RuntimeError:
                        logging.warning("오토바이 접근 불가")
                        self.motorcycle = None

        except Exception as e:
            logging.error(f"오토바이 제어 오류: {e}")

    def _check_rain_triggers(self, player_location):
        """Sub3 방식: 위치 기반 비 트리거 체크 (50m 이내 접근 시)"""
        try:
            # 1. 비 시작 트리거
            if not self.rain_started:
                distance_to_rain_trigger = player_location.distance(self.rain_trigger_location)

                if distance_to_rain_trigger <= self.rain_trigger_radius:
                    logging.info(f"🌧️ 비 시작 트리거! (거리: {distance_to_rain_trigger:.1f}m)")
                    self._start_rain()
                    self.rain_started = True

            # 2. 비 그침 트리거
            elif self.rain_started and not self.rain_stopped:
                distance_to_rain_stop = player_location.distance(self.rain_stop_location)

                if distance_to_rain_stop <= self.rain_stop_radius:
                    logging.info(f"☀️ 비 그침 트리거! (거리: {distance_to_rain_stop:.1f}m)")
                    self._stop_rain()
                    self.rain_stopped = True

        except Exception as e:
            logging.error(f"비 트리거 체크 오류: {e}")

    def _start_rain(self):
        """비 시작 (Sub3 방식)"""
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
            logging.info("[WEATHER] Rain started (location-based trigger)")
        except Exception as e:
            logging.error(f"비 시작 실패: {e}")

    def _stop_rain(self):
        """비 그침 (Sub3 방식)"""
        try:
            clear_weather = carla.WeatherParameters.ClearNoon
            clear_weather.precipitation = 0.0
            clear_weather.precipitation_deposits = 0.0
            self.world.set_weather(clear_weather)
            self.hud.notification("☀️ Rain stopped", seconds=3.0)
            logging.info("[WEATHER] Rain stopped (location-based trigger)")
        except Exception as e:
            logging.error(f"비 그침 실패: {e}")

    def _check_motorcycle_spawn(self, player_location):
        """Sub3 방식: 위치 기반 오토바이 스폰 체크 (50m 이내 접근 시)"""
        try:
            # 이미 스폰되었으면 스킵
            if self.motorcycle_spawned:
                return

            # 오토바이 스폰 위치까지 거리 체크
            distance_to_spawn = player_location.distance(self.motorcycle_spawn_location)

            if distance_to_spawn <= self.motorcycle_spawn_distance:
                logging.info(f"🏍️ 오토바이 스폰 트리거! (거리: {distance_to_spawn:.1f}m)")
                self.spawn_motorcycle()
                self.motorcycle_spawned = True

        except Exception as e:
            logging.error(f"오토바이 스폰 체크 오류: {e}")

    def setup_traffic_lights(self):
        """Sub3 방식 완전 복제: 신호등 초기 설정 (짧은 주기, 초기 Green)"""
        try:
            # 모든 신호등 찾아서 초기 설정
            traffic_lights = self.world.get_actors().filter('traffic.traffic_light')

            for light in traffic_lights:
                # Sub3와 동일: 초기에는 Green으로 시작
                light.set_state(carla.TrafficLightState.Green)
                light.set_green_time(self.light_green)
                light.set_yellow_time(self.light_yellow)
                light.set_red_time(self.light_red)

            logging.info(f"[TRAFFIC] {len(list(traffic_lights))} traffic lights configured (R:{self.light_red}s, Y:{self.light_yellow}s, G:{self.light_green}s)")

            # 각 신호등 초기화
            now = time.time()
            for light in traffic_lights:
                self._tl_last[light.id] = (light.get_state(), now)
                # Sub3와 동일: frozen 상태면 해제
                if light.is_frozen():
                    light.freeze(False)

        except Exception as e:
            logging.error(f"Traffic light setup failed: {e}")

    def update_traffic_lights(self):
        """Sub3 방식 완전 복제: 신호등 타이밍 강제 업데이트"""
        if not hasattr(self, '_light_update_counter'):
            self._light_update_counter = 0

        self._light_update_counter += 1

        # 5프레임마다만 업데이트 (성능 최적화)
        if self._light_update_counter % 5 == 0:
            traffic_lights = self.world.get_actors().filter('traffic.traffic_light')
            for light in traffic_lights:
                if light.is_frozen():
                    light.freeze(False)  # Unfreeze if stuck
                light.set_green_time(self.light_green)
                light.set_yellow_time(self.light_yellow)
                light.set_red_time(self.light_red)

        # 2초마다 강제 스킵 로직 (120프레임)
        if self._light_update_counter % 120 == 0:
            now = time.time()
            traffic_lights = self.world.get_actors().filter('traffic.traffic_light')
            for light in traffic_lights:
                st = light.get_state()
                lid = light.id
                prev = self._tl_last.get(lid)
                if not prev or prev[0] != st:
                    self._tl_last[lid] = (st, now)
                    continue

                # 빨간불이 설정 시간보다 오래되면 전체 그룹을 초록불로 강제 전환
                if st == carla.TrafficLightState.Red and (now - prev[1]) > (self.light_red + 0.05):
                    group = light.get_group_traffic_lights()
                    for l in (group if group else [light]):
                        l.set_state(carla.TrafficLightState.Green)
                        self._tl_last[l.id] = (carla.TrafficLightState.Green, now)

    def monitor_pedestrians(self):
        """보행자 상태 모니터링 및 새 목표 설정 - 통합된 버전"""
        if not self._has_pedestrians():
            return

        try:
            for i, (walker, controller) in enumerate(self.child_walkers):
                if not self._is_actor_alive(walker, controller):
                    continue

                self._log_pedestrian_state(i, walker)

                if self._is_pedestrian_stopped(walker):
                    self._redirect_pedestrian(walker, controller, i)

                self._check_pedestrian_reached_road(walker, controller, i)

        except Exception as e:
            self._handle_pedestrian_monitoring_error(e)

    def _has_pedestrians(self):
        """보행자 존재 여부 확인"""
        return hasattr(self, 'child_walkers') and len(self.child_walkers) > 0

    def _is_actor_alive(self, walker, controller):
        """액터 생존 상태 확인"""
        return walker and walker.is_alive and controller and controller.is_alive

    def _log_pedestrian_state(self, index, walker):
        """보행자 상태 로깅"""
        if self.scenario_timer % 60 == 0:  # 1초마다
            current_loc = walker.get_location()
            velocity = walker.get_velocity()
            speed = math.sqrt(velocity.x**2 + velocity.y**2 + velocity.z**2)
            logging.info(f"보행자 #{index}: 위치({current_loc.x:.1f}, {current_loc.y:.1f}) 속도({speed:.2f}m/s)")

    def _is_pedestrian_stopped(self, walker):
        """보행자 정지 상태 확인"""
        velocity = walker.get_velocity()
        speed = math.sqrt(velocity.x**2 + velocity.y**2 + velocity.z**2)
        return speed < 0.1

    def _redirect_pedestrian(self, walker, controller, index):
        """보행자 재방향 설정"""
        logging.warning(f"보행자 #{index}가 정지됨 - 새로운 목표 설정")

        # 플레이어 차량 근처의 도로로 이동하도록 설정
        player_location = self.player.get_location()
        player_rotation = self.player.get_transform().rotation
        forward_vector = player_rotation.get_forward_vector()

        # 차량 진행 방향 앞쪽 10-20m 지점을 목표로 설정
        target_distance = random.uniform(10.0, 20.0)
        target_location = carla.Location(
            x=player_location.x + forward_vector.x * target_distance,
            y=player_location.y + forward_vector.y * target_distance,
            z=0.0
        )

        controller.go_to_location(target_location)
        logging.info(f"새로운 목표 설정: ({target_location.x:.1f}, {target_location.y:.1f})")

    def _check_pedestrian_reached_road(self, walker, controller, index):
        """보행자가 도로에 도달했는지 확인"""
        current_loc = walker.get_location()
        road_waypoint = self.world.get_map().get_waypoint(current_loc, project_to_road=True)

        if road_waypoint and road_waypoint.lane_type != carla.LaneType.Sidewalk:
            logging.info(f"보행자 #{index}가 도로에 도달했습니다!")
            controller.stop()
            logging.info(f"보행자 #{index} 이동 중지")

    def _handle_pedestrian_monitoring_error(self, error):
        """보행자 모니터링 오류 처리"""
        logging.error(f"보행자 모니터링 오류: {error}")

    def destroy(self):
        """리소스 정리 (Sub3 방식: CSV 버퍼 플러시 포함)"""
        print("🧹 리소스 정리 시작...")

        # Sub3 방식: CSV 로깅 버퍼 플러시
        if hasattr(self, '_log_buffer') and self._log_buffer and self.csv_writer:
            try:
                logging.info(f"📊 CSV 로그 저장 중... ({len(self._log_buffer)}개 행)")
                self.csv_writer.writerows(self._log_buffer)
                self._log_buffer.clear()
                logging.info("✅ CSV 로그 저장 완료")
            except Exception as e:
                logging.error(f"CSV 로그 저장 실패: {e}")

        # CSV 파일 닫기
        if hasattr(self, 'csv_file') and self.csv_file:
            try:
                self.csv_file.close()
                logging.info("✅ CSV 파일 닫기 완료")
            except Exception as e:
                logging.error(f"CSV 파일 닫기 실패: {e}")

        # 센서 정리
        sensors = [
            self.camera_manager.sensor,
            self.collision_sensor.sensor,
            self.lane_invasion_sensor.sensor,
            self.gnss_sensor.sensor]
        for sensor in sensors:
            if sensor is not None:
                sensor.stop()
                sensor.destroy()

        # 플레이어 정리
        if self.player is not None:
            self.player.destroy()
            print("✅ 플레이어 정리 완료")

        # 보행자 정리 (spawn_npc.py 로직 활용)
        if hasattr(self, 'child_walkers'):
            for i, (walker, controller) in enumerate(self.child_walkers):
                try:
                    if controller and controller.is_alive:
                        controller.stop()
                        controller.destroy()
                        print(f"✅ 보행자 #{i} 컨트롤러 정리 완료")
                    if walker and walker.is_alive:
                        walker.destroy()
                        print(f"✅ 보행자 #{i} 정리 완료")
                except Exception as e:
                    print(f"❌ 보행자 #{i} 정리 중 오류: {e}")

        # 오토바이 정리
        if self.motorcycle is not None and self.motorcycle.is_alive:
            try:
                self.motorcycle.destroy()
                print("✅ 오토바이 정리 완료")
            except Exception as e:
                print(f"❌ 오토바이 정리 중 오류: {e}")

        print("✅ 모든 리소스 정리 완료")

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
                if not hasattr(self, '_start_count'):
                    self._start_count = 3
                    self._start_next_wall = time.time() + 1.0
                    self.hud.show_center_overlay("Scenario will start in 3", dim_alpha=180)
                print("🎉 연습 완료! 카운트다운 시작...")
            else:
                # 다음 단계 안내 표시
                self.show_practice_instruction()

    # === 시나리오 시작 API (Sub3 방식: CSV 로깅 포함) ===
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

            # Sub3 방식: CSV 로깅 시작
            self._ensure_logging_open()
            self.log_enabled = True
            self._next_log_t = None
            self._prev_state = None

            # 중앙 오버레이 숨김
            self.hud.hide_center_overlay()

            self.hud.notification("🚗 Sub-Scenario 4 Started!", seconds=3.0)
            logging.info("Sub-Scenario 4 Started")
            self._set_speed_limit(self._dynamic_speed_limit)
            self._reset_step_progress()
            if self.scenario_steps:
                self._apply_step_entry_actions(self.scenario_steps[self.current_step_index])
            self._announce_current_step()
        except Exception as e:
            print(f"시나리오 시작 실패: {e}")
            logging.error(f"시나리오 시작 실패: {e}")

    def _setup_scenario_steps(self):
        """시나리오 단계 구성 및 최종 목적지 설정"""
        self.scenario_steps = [
            {
                "name": "Segment 1: Start",
                "location": carla.Location(x=-18.1, y=2.5, z=0.0),
                "instruction": "Scenario start."
            },
            {
                "name": "Segment 2: First Traffic Light",
                "location": carla.Location(x=39.9, y=2.2, z=0.0),
                "instruction": "Wait for red light.",
                "traffic_light_control": True,
                "traffic_light_trigger_distance": 80.0,
                "traffic_light_red_duration": 5.0
            },
            {
                "name": "Segment 2.5: First Right Turn",
                "location": carla.Location(x=13.0, y=6.1, z=0.0),
                "nav": "Turn Right",
                "instruction": "Take the first right turn."
            },
            {
                "name": "Segment 3: Traffic Light",
                "location": carla.Location(x=24.3, y=72.0, z=0.0),
                "instruction": "Stop for the red light.",
                "stop_duration": 2.0,
                "stop_message": "Hold brake for 2 s"
            },
            {
                "name": "Segment 3.5: Prepare Lane Change",
                "location": carla.Location(x=24.0, y=95.0, z=0.0),
                "instruction": "Prepare for lane change."
            },
            {
                "name": "Segment 3.6: Lane Change Right",
                "location": carla.Location(x=24.0, y=115.0, z=0.0),
                "nav": "Move to Lane 2",
                "instruction": "Change to the right lane."
            },
            {
                "name": "Segment 3.7: Lane Stabilize",
                "location": carla.Location(x=24.0, y=135.0, z=0.0),
                "instruction": "Maintain right lane."
            },
            {
                "name": "Segment 3.8: Continue",
                "location": carla.Location(x=24.0, y=155.0, z=0.0),
                "instruction": "Continue straight."
            },
            {
                "name": "Segment 4: Approach Ramp",
                "location": carla.Location(x=24.3, y=174.2, z=0.0),
                "instruction": "Approaching ramp area.",
                "always_green": True,
                "always_green_radius": 60.0
            },
            {
                "name": "Segment 5: Ramp Entry",
                "location": carla.Location(x=40.0, y=220.0, z=0.0),
                "nav": "Turn Right",
                "instruction": "Enter the ramp.",
                "always_green": True,
                "always_green_radius": 60.0
            },
            {
                "name": "Segment 6: Accelerate",
                "location": carla.Location(x=60.0, y=260.0, z=0.0),
                "nav": "Speed 90",
                "instruction": "Accelerate to 90 km/h.",
                "speed_limit": 90
            },
            {
                "name": "Segment 7: Cruise",
                "location": carla.Location(x=95.0, y=340.0, z=0.0),
                "instruction": "Maintain speed on highway.",
                "trigger_distance": 50.0,  # 고속도로: 넓은 감지 범위
                "no_auto_skip": True  # 고속도로 구간은 자동 스킵 금지
            },
            {
                "name": "Segment 7.5: Highway Mid",
                "location": carla.Location(x=60.0, y=100.0, z=0.0),
                "instruction": "Continue on highway.",
                "trigger_distance": 50.0,  # 고속도로: 넓은 감지 범위
                "no_auto_skip": True  # 고속도로 구간은 자동 스킵 금지
            },
            {
                "name": "Segment 7.6: Highway Continue",
                "location": carla.Location(x=40.0, y=-20.0, z=0.0),
                "instruction": "Continue on highway.",
                "trigger_distance": 50.0,  # 고속도로: 넓은 감지 범위
                "no_auto_skip": True  # 고속도로 구간은 자동 스킵 금지
            },
            {
                "name": "Segment 7.7: Highway Late",
                "location": carla.Location(x=25.0, y=-100.0, z=0.0),
                "instruction": "Approaching exit.",
                "trigger_distance": 50.0,  # 고속도로: 넓은 감지 범위
                "no_auto_skip": True  # 고속도로 구간은 자동 스킵 금지
            },
            {
                "name": "Segment 7.8: Exit Approach",
                "location": carla.Location(x=15.0, y=-150.0, z=0.0),
                "instruction": "Prepare for exit.",
                "trigger_distance": 50.0,  # 고속도로: 넓은 감지 범위
                "no_auto_skip": True  # 고속도로 구간은 자동 스킵 금지
            },
            {
                "name": "Segment 7.9: Exit Prepare Right",
                "location": carla.Location(x=-20.0, y=-186.5, z=0.0),
                "nav": "Turn Right",
                "instruction": "Prepare to turn right at exit.",
                "trigger_distance": 50.0,
                "force_switch_radius": 50.0  # 50m 이내 강제 전환
            },
            {
                "name": "Segment 8: Exit Right",
                "location": carla.Location(x=12.4, y=-187.0, z=0.0),
                "nav": "Turn Right",
                "instruction": "Turn right at the exit.",
                "trigger_distance": 30.0
            },
            {
                "name": "Segment 9: Lane Change Left",
                "location": carla.Location(x=31.2, y=-149.0, z=0.0),
                "nav": "Move to Lane 1",
                "instruction": "Change to the left lane."
            },
            {
                "name": "Segment 10: Lane Change Right",
                "location": carla.Location(x=25.0, y=-130.0, z=0.0),
                "instruction": "Return to the right lane and slow to 60 km/h.",
                "speed_limit": 60
            },
            {
                "name": "Segment 11: Final Left",
                "location": carla.Location(x=30.3, y=-106.2, z=0.0),
                "nav": "Turn Left",
                "instruction": "Left turn at the T-junction."
            },
            {
                "name": "Segment 11.5: Motorcycle Zone",
                "location": carla.Location(x=96.4, y=-49.1, z=0.0),
                "instruction": "Watch for motorcycle ahead."
            },
            {
                "name": "Segment 12: Finish",
                "location": carla.Location(x=100.0, y=31.9, z=0.0),
                "nav": "Stop",
                "instruction": "Stop to finish the scenario.",
                "stop_duration": 0,
                "final": True
            }
        ]
        self.current_step_index = 0
        self.final_destination = self.scenario_steps[-1]['location']
        self.spawn_location = self.scenario_steps[0]['location']

        # 내비게이션 상태 초기화
        self.nav_distance = 0.0
        first_step = self.scenario_steps[0] if self.scenario_steps else {}
        self.nav_direction = first_step.get('nav', '')
        self.nav_next_text = first_step.get('instruction', '')
        total = len(self.scenario_steps)
        self.nav_waypoint_info = f"00/{total:02d}"
        self.nav_next_distance = 0.0
        self.destination_set = False

        # 속도 제한 동적 관리 (기본 60 km/h)
        self._dynamic_speed_limit = 60.0
        self._reset_step_progress()

    def _reset_step_progress(self):
        self._step_progress = {
            'entered': False,
            'closest': float('inf'),
            'step_index': self.current_step_index
        }

    def _is_waypoint_behind(self, player_location, waypoint_location, distance, threshold=50.0):
        """waypoint가 차량 뒤쪽에 있는지 감지 (전방 벡터 내적 사용)"""
        try:
            # 거리가 충분히 멀지 않으면 뒤쪽 판정 안함 (너무 가까우면 오판 가능)
            if distance < threshold:
                return False

            # 차량의 전방 벡터 가져오기
            player_transform = self.player.get_transform()
            forward_vector = player_transform.rotation.get_forward_vector()

            # 차량 → waypoint 벡터
            to_waypoint = carla.Vector3D(
                x=waypoint_location.x - player_location.x,
                y=waypoint_location.y - player_location.y,
                z=0.0  # 2D 평면에서만 계산
            )

            # 내적 계산: 음수면 뒤쪽, 양수면 앞쪽
            dot_product = (forward_vector.x * to_waypoint.x +
                          forward_vector.y * to_waypoint.y)

            # 뒤쪽에 있고(dot < 0) 충분히 멀리 있으면(거리 > threshold) True
            is_behind = (dot_product < 0 and distance > threshold)

            if is_behind:
                logging.debug(f"Waypoint는 차량 뒤쪽 {distance:.1f}m (내적: {dot_product:.2f})")

            return is_behind

        except Exception as e:
            logging.warning(f"뒤쪽 waypoint 감지 실패: {e}")
            return False

    def _check_force_switch_waypoints(self, player_location):
        """force_switch_radius가 있는 waypoint에 접근 시 강제 전환 (한 번만)"""
        try:
            # 이미 전환한 waypoint 추적
            if not hasattr(self, '_force_switched_steps'):
                self._force_switched_steps = set()

            for i, step in enumerate(self.scenario_steps):
                force_radius = step.get('force_switch_radius')
                if not force_radius:
                    continue

                # 이미 이 waypoint로 force switch했으면 스킵 (무한 루프 방지)
                if i in self._force_switched_steps:
                    continue

                # 현재 waypoint가 아닌 경우만 체크
                if i == self.current_step_index:
                    continue

                step_location = step['location']
                distance = player_location.distance(step_location)

                # force_switch_radius 이내면 강제 전환
                if distance <= force_radius:
                    logging.info(f"🎯 Force switch 감지! Segment {i} (거리: {distance:.1f}m, 반경: {force_radius}m)")
                    self._force_switched_steps.add(i)  # 전환 완료 표시
                    return i

            return None

        except Exception as e:
            logging.error(f"Force switch 체크 실패: {e}")
            return None

    def _find_closest_waypoint(self, player_location):
        """현재 위치에서 가장 가까운 waypoint 찾기 (전체 검색, 100m 이내만)"""
        try:
            min_distance = float('inf')
            closest_index = self.current_step_index

            # 전체 waypoint 검색 (뒤쪽 포함)
            for i in range(len(self.scenario_steps)):
                step_location = self.scenario_steps[i]['location']
                distance = player_location.distance(step_location)

                # 100m 이내의 waypoint 중 가장 가까운 것 찾기
                if distance < min_distance and distance <= 100.0:
                    min_distance = distance
                    closest_index = i

            # 100m 이내에 waypoint가 없으면 현재 이후 중에서 가장 가까운 것
            if min_distance > 100.0:
                for i in range(self.current_step_index, len(self.scenario_steps)):
                    step_location = self.scenario_steps[i]['location']
                    distance = player_location.distance(step_location)

                    if distance < min_distance:
                        min_distance = distance
                        closest_index = i

            logging.info(f"가장 가까운 waypoint: Segment {closest_index} (거리: {min_distance:.1f}m)")
            return closest_index

        except Exception as e:
            logging.error(f"가장 가까운 waypoint 찾기 실패: {e}")
            return self.current_step_index


    def _update_navigation_overlay(self, player_location):
        if not self.scenario_steps:
            self.nav_direction = ""
            self.nav_next_text = ""
            self.nav_waypoint_info = ""
            self.nav_distance = 0.0
            self.nav_next_distance = 0.0
            return

        active_index = min(self.current_step_index, len(self.scenario_steps) - 1)
        active_step = self.scenario_steps[active_index]
        distance = player_location.distance(active_step['location']) if player_location else 0.0

        self.nav_distance = distance
        self.nav_next_distance = distance

        step_count = len(self.scenario_steps)
        display_index = min(active_index + 1, step_count)
        self.nav_waypoint_info = f"{display_index:02d}/{step_count:02d}"

        nav_label = active_step.get('nav', '') or ''
        trigger_distance = active_step.get('trigger_distance', 12.0)

        # 현재 waypoint가 중요한 방향 전환인지 확인
        current_is_important = nav_label and (
            ('turn' in nav_label.lower()) or
            ('lane' in nav_label.lower()) or
            ('change' in nav_label.lower())
        )

        # 다음 waypoint 미리 확인 (방향 전환이 있는지)
        # 단, 현재 waypoint가 이미 중요한 방향 전환이면 다음을 미리 표시하지 않음
        if not current_is_important and active_index + 1 < len(self.scenario_steps):
            next_step = self.scenario_steps[active_index + 1]
            next_nav = next_step.get('nav', '')
            next_distance = player_location.distance(next_step['location']) if player_location else 999.0

            # 다음 waypoint에 중요한 방향 전환이 있고 100m 이내면 미리 표시
            if next_nav and next_distance <= 100.0:
                is_important = ('turn' in next_nav.lower()) or ('lane' in next_nav.lower()) or ('change' in next_nav.lower())
                if is_important:
                    # 다음 waypoint의 방향 전환을 미리 표시
                    self.nav_direction = next_nav
                    if next_distance <= 15.0:
                        self.nav_next_text = f"{next_nav} now"
                    else:
                        self.nav_next_text = f"{next_nav} in {int(next_distance)} m"
                    return

        # 일반적인 처리 (Sub3 방식: 항상 거리 표시)
        self.nav_direction = nav_label if nav_label else "Go Straight"

        # Sub3 방식: 모든 경우에 거리 표시
        if nav_label and nav_label.lower() not in ('stop',):
            if distance <= trigger_distance:
                self.nav_next_text = f"{nav_label} now"
            else:
                self.nav_next_text = f"{nav_label} in {int(distance)} m"
        else:
            # nav_label이 없거나 stop인 경우 → "Go straight in XXm"
            if distance > 1.0:
                self.nav_next_text = f"Go Straight in {int(distance)} m"
            else:
                self.nav_next_text = "Continue"

    def _announce_current_step(self):
        if not self.scenario_steps or self.current_step_index >= len(self.scenario_steps):
            return

        if self._step_last_announced == self.current_step_index:
            return

        step = self.scenario_steps[self.current_step_index]
        self._step_last_announced = self.current_step_index

        extras = []
        blinker = step.get('blinker', 'OFF')
        if blinker and blinker != 'OFF':
            extras.append(f"Blinker: {blinker.title()}")
        if step.get('speed_limit'):
            extras.append(f"Speed target: {step['speed_limit']} km/h")
        if step.get('weather') == 'rain':
            extras.append("Weather: Rain")
        if step.get('weather') == 'clear':
            extras.append("Weather: Clear")
        if step.get('stop_duration', 0) > 0:
            extras.append(f"Stop for {step['stop_duration']}s")

        message_parts = [step.get('name', 'Segment')]
        short_instruction = step.get('instruction', '').strip()
        if short_instruction:
            message_parts.append(short_instruction)
        if extras:
            message_parts.append(' / '.join(extras))

        self.hud.notification(' - '.join(filter(None, message_parts)), seconds=3.0)

        try:
            player_location = self.player.get_location() if self.player else None
        except Exception:
            player_location = None
        if player_location:
            self._update_navigation_overlay(player_location)
        else:
            self.nav_direction = step.get('nav', '') or ''
            self.nav_next_text = step.get('instruction', '') or ''
            total = len(self.scenario_steps)
            current = min(self.current_step_index + 1, total)
            self.nav_waypoint_info = f"{current:02d}/{total:02d}"

    def _execute_step_actions(self, step):
        instruction = step.get('instruction')
        if instruction:
            self.hud.notification(instruction, seconds=3.0)

        stop_duration = step.get('stop_duration', 0)
        if stop_duration and stop_duration > 0:
            self._pending_stop = {
                'duration': stop_duration,
                'message': step.get('stop_message', 'Hold brake'),
                'end_time': None
            }

        if step.get('final'):
            self.hud.notification("Scenario objective reached. Bring the vehicle to a complete stop.", seconds=4.0)

        tl_state = step.get('traffic_light_state')
        if tl_state:
            hold = step.get('traffic_light_hold')
            self._set_traffic_light_state(tl_state, duration=hold)

        if step.get('delayed_green_trigger'):
            trigger = next(iter(getattr(self, '_delayed_green_targets', [])), None)
            if trigger:
                delay = trigger.get('delay', 5.0)
                lights = self._find_lights_in_radius(trigger.get('location'), trigger.get('radius', 40.0))
                light_ids = []
                for member in lights:
                    try:
                        member.set_state(carla.TrafficLightState.Red)
                        member.freeze(True)
                        light_ids.append(member.id)
                    except Exception:
                        continue
                if light_ids:
                    release_time = time.time() + max(0.0, delay)
                    self._delayed_green_releases.append({
                        'light_ids': light_ids,
                        'release_time': release_time
                    })

    def _apply_step_entry_actions(self, step):
        """단계 진입 시 실행할 액션 (예: 속도 제한 변경 등)"""
        # 속도 제한 변경
        if step.get('speed_limit'):
            self._set_speed_limit(step['speed_limit'])

        # 날씨와 오토바이는 위치 기반 트리거로만 처리
        # waypoint 단계에서는 처리 안함

    def _set_speed_limit(self, limit_kph):
        try:
            self._dynamic_speed_limit = float(limit_kph)
        except (TypeError, ValueError):
            return

        try:
            if self.player and self.player.is_alive:
                self.player.set_speed_limit(self._dynamic_speed_limit)
        except Exception:
            pass

        self.hud.notification(f"Speed limit set to {int(self._dynamic_speed_limit)} km/h", seconds=2.0)

    def _set_wiper_level(self, level):
        try:
            level_int = max(0, min(int(level), 3))
        except (TypeError, ValueError):
            level_int = 0

        previous_level = getattr(self, '_wiper_level', 0)
        self._wiper_level = level_int

        controller = getattr(self, 'controller', None)
        if controller is None and hasattr(self, 'parent'):
            controller = getattr(self.parent, 'controller', None)
        if controller is not None:
            setattr(controller, '_wiper_level', level_int)

        if level_int != previous_level:
            status_msg = 'Wiper: ON' if level_int > 0 else 'Wiper: OFF'
            self.hud.notification(status_msg, seconds=2.0)

    def _apply_weather_state(self, state):
        if state == self._weather_state:
            return

        if state == 'rain':
            rainy = carla.WeatherParameters(
                cloudiness=90.0,
                precipitation=70.0,
                precipitation_deposits=60.0,
                wind_intensity=50.0,
                sun_azimuth_angle=200.0,
                sun_altitude_angle=5.0,
                fog_density=0.2
            )
            self.world.set_weather(rainy)
            self.hud.notification("🌧️ Rain started", seconds=3.0)
        elif state == 'clear':
            self.world.set_weather(carla.WeatherParameters.ClearNoon)
            self.hud.notification("☀️ Weather cleared", seconds=3.0)

        self._weather_state = state

    def _finalize_scenario(self):
        self.await_exit = True
        self.hud.show_center_overlay("Scenario complete.\nPress O (Circle) to exit.", dim_alpha=180)
        self._set_wiper_level(0)
        self._apply_weather_state('clear')
        self._set_traffic_light_state('green', freeze=False)
        self._traffic_light_triggered = False

    def _cache_scenario_traffic_light(self):
        try:
            for idx, step in enumerate(self.scenario_steps):
                if step.get('traffic_light_state'):
                    self._traffic_light_step_index = idx
                    self._traffic_light_hold_duration = step.get('traffic_light_hold', 4.0)
                    location = step['location']
                    break
            else:
                return
        except Exception:
            return

        light = self._find_traffic_light_near(location, radius=35.0)
        if light:
            self._scenario_traffic_light = light
            group = light.get_group_traffic_lights() or [light]
            self._scenario_light_group_ids = {member.id for member in group}
            logging.info("Scenario traffic light cached at %.1f, %.1f", location.x, location.y)
            self._traffic_light_triggered = False
            self._traffic_light_release_time = None
            self._traffic_light_release_target = None
            try:
                self._set_light_group_state(light, carla.TrafficLightState.Green, freeze=True)
                self._traffic_light_triggered = True
            except Exception as exc:
                logging.warning("Failed to preset traffic light to green: %s", exc)

    def _find_traffic_light_near(self, location, radius=30.0):
        try:
            actors = self.world.get_actors().filter('traffic.traffic_light*')
        except Exception:
            return None

        closest = None
        best_dist = float('inf')
        for light in actors:
            try:
                light_loc = light.get_transform().location
                dist = light_loc.distance(location)
                if dist < radius and dist < best_dist:
                    closest = light
                    best_dist = dist
            except Exception:
                continue
        return closest

    @staticmethod
    def _set_light_group_state(light, state, freeze=True):
        if not light:
            return
        group = light.get_group_traffic_lights() or [light]
        for member in group:
            member.set_state(state)
            member.freeze(freeze)

    def _set_traffic_light_state(self, state, duration=None, freeze=True):
        if not self._scenario_traffic_light:
            self._cache_scenario_traffic_light()
        light = self._scenario_traffic_light
        if not light:
            return

        desired = state.lower() if isinstance(state, str) else 'green'
        if desired != 'green':
            desired = 'green'

        try:
            self._set_light_group_state(light, carla.TrafficLightState.Green, True)
            self._traffic_light_release_time = None
            self._traffic_light_release_target = None
            self._traffic_light_triggered = True
        except Exception as exc:
            logging.warning("Traffic light control failed: %s", exc)

    def _update_scenario_traffic_light(self, player_location):
        if self._traffic_light_step_index is None:
            return
        if not player_location:
            return
        if not self._scenario_traffic_light:
            self._cache_scenario_traffic_light()
        if not self._scenario_traffic_light:
            return
        if self._traffic_light_triggered:
            try:
                self._set_light_group_state(self._scenario_traffic_light, carla.TrafficLightState.Green, freeze=True)
            except Exception:
                pass
            return

        try:
            step = self.scenario_steps[self._traffic_light_step_index]
        except (IndexError, TypeError):
            return

        trigger_distance = step.get('traffic_light_trigger_distance', 20.0)
        distance = player_location.distance(step['location'])
        if distance <= trigger_distance:
            desired_state = step.get('traffic_light_state', 'green').lower()
            if desired_state != 'green':
                desired_state = 'green'
            self._set_light_group_state(self._scenario_traffic_light, carla.TrafficLightState.Green, freeze=True)
            self._traffic_light_triggered = True

    def _enforce_scenario_light_green(self):
        target_ids = set(self._scenario_light_group_ids)
        target_ids.update(getattr(self, '_always_green_light_ids', set()))
        if not target_ids:
            return
        try:
            actors = self.world.get_actors().filter('traffic.traffic_light*')
        except Exception:
            return
        for light in actors:
            if light.id in target_ids:
                try:
                    light.set_state(carla.TrafficLightState.Green)
                    light.freeze(True)
                except Exception:
                    continue

    def _initialize_always_green_lights(self):
        self._always_green_light_ids = set()
        if not getattr(self, 'scenario_steps', None):
            return
        for step in self.scenario_steps:
            if step.get('always_green'):
                radius = step.get('always_green_radius', 50.0)
                self._capture_always_green_lights(step['location'], radius)
        for target in getattr(self, '_always_green_targets', []):
            loc = target.get('location')
            rad = target.get('radius', 45.0)
            if loc:
                self._capture_always_green_lights(loc, rad)

    def _find_lights_in_radius(self, location, radius=45.0):
        lights = []
        try:
            actors = self.world.get_actors().filter('traffic.traffic_light*')
        except Exception:
            return lights

        for light in actors:
            try:
                if light.get_transform().location.distance(location) > radius:
                    continue
                group = light.get_group_traffic_lights() or [light]
                lights.extend(group)
            except Exception:
                continue
        return lights

    def _capture_always_green_lights(self, location, radius=45.0):
        for member in self._find_lights_in_radius(location, radius):
            try:
                member.set_state(carla.TrafficLightState.Green)
                member.freeze(True)
            except Exception:
                pass
            self._always_green_light_ids.add(member.id)

    def _initialize_delayed_green_lights(self):
        self._delayed_green_releases = []
        for target in getattr(self, '_delayed_green_targets', []):
            loc = target.get('location')
            if not loc:
                continue
            radius = target.get('radius', 40.0)
            delay = target.get('delay', 5.0)
            lights = self._find_lights_in_radius(loc, radius)
            light_ids = []
            for member in lights:
                try:
                    member.set_state(carla.TrafficLightState.Red)
                    member.freeze(True)
                    light_ids.append(member.id)
                except Exception:
                    continue
            if light_ids:
                release_time = time.time() + max(0.0, delay)
                self._delayed_green_releases.append({
                    'light_ids': light_ids,
                    'release_time': release_time
                })

    def _control_traffic_lights(self, player_location):
        """Sub3 방식: 특정 위치 기반 신호등 제어 (빨간불 5초 → 초록불)"""
        if not self.scenario_steps or self.current_step_index >= len(self.scenario_steps):
            return

        current_step = self.scenario_steps[self.current_step_index]

        # 신호등 제어가 필요한 단계인지 확인
        if not current_step.get('traffic_light_control'):
            return

        # 이미 트리거되었는지 확인
        trigger_key = f'_tl_triggered_step_{self.current_step_index}'
        if getattr(self, trigger_key, False):
            # 타이머 체크: 빨간불 지속 시간이 지났으면 초록불로 변경
            timer_key = f'_tl_timer_step_{self.current_step_index}'
            if hasattr(self, timer_key):
                timer_value = getattr(self, timer_key)
                current_time = time.time()
                remaining = timer_value - current_time

                # 디버그: 남은 시간 표시 (1초마다)
                if not hasattr(self, '_timer_last_log') or (current_time - self._timer_last_log) > 1.0:
                    logging.info(f"🚦 타이머 대기 중... 남은 시간: {remaining:.1f}s")
                    self._timer_last_log = current_time

                if current_time >= timer_value:
                    logging.info(f"🚦 타이머 완료! 초록불로 전환")
                    self._restore_traffic_lights_to_green()
                    delattr(self, timer_key)
                    if hasattr(self, '_timer_last_log'):
                        delattr(self, '_timer_last_log')
            return

        # 트리거 거리 확인
        trigger_distance = current_step.get('traffic_light_trigger_distance', 80.0)
        step_location = current_step['location']
        distance_to_step = player_location.distance(step_location)

        if distance_to_step <= trigger_distance:
            logging.info(f"🚦 신호등 제어 트리거! Segment {self.current_step_index} at {step_location} (거리: {distance_to_step:.1f}m)")

            # 신호등 제어 시작
            red_duration = current_step.get('traffic_light_red_duration', 5.0)

            # 빨간불 먼저 설정 (즉시 표시)
            self._set_intersection_lights_red(step_location, red_duration)

            # 트리거 완료 플래그 (단계별로 별도 관리)
            setattr(self, trigger_key, True)

            logging.info(f"🚦 빨간불 {red_duration}초 표시 후 자동으로 초록불로 전환 예정")

    def _set_intersection_lights_red(self, location, red_duration=5.0):
        """Sub3 방식 완전 복제: 교차로 신호등을 빨간불로 설정"""
        try:
            traffic_lights = self.world.get_actors().filter('traffic.traffic_light')

            # 위치 근처(60m 반경) 신호등 찾기
            nearby_lights = []

            for light in traffic_lights:
                try:
                    light_location = light.get_transform().location
                    distance = location.distance(light_location)

                    if distance <= 60.0:
                        nearby_lights.append(light)
                except Exception:
                    continue

            logging.info(f"🚦 근처 신호등: {len(nearby_lights)}개 발견 at {location}")

            # 근처 신호등들을 즉시 빨간불로 설정
            controlled_count = 0
            now = time.time()

            for light in nearby_lights:
                try:
                    # 신호등 그룹의 모든 신호등 제어
                    group = light.get_group_traffic_lights() or [light]
                    for member in group:
                        # Sub3 방식: freeze 사용 안하고 단순히 상태만 변경
                        member.set_state(carla.TrafficLightState.Red)
                        member.set_red_time(red_duration)
                        member.set_green_time(self.light_green)
                        member.set_yellow_time(self.light_yellow)
                        controlled_count += 1
                        # _tl_last 업데이트
                        self._tl_last[member.id] = (carla.TrafficLightState.Red, now)
                        logging.debug(f"신호등 ID {member.id} at {member.get_transform().location} → 빨간불")
                except Exception as e:
                    logging.warning(f"신호등 설정 실패: {e}")
                    continue

            logging.info(f"🚦 신호등 {controlled_count}개를 빨간불로 설정 완료! ({red_duration}초간)")
            self.hud.notification(f"🚦 RED light ({int(red_duration)}s) → GREEN", seconds=3.0)

            # 타이머 설정: red_duration 초 후 초록불로 변경
            timer_key = f'_tl_timer_step_{self.current_step_index}'
            timer_value = time.time() + red_duration
            setattr(self, timer_key, timer_value)
            logging.info(f"🚦 타이머 설정 완료: {red_duration}s 후 초록불 (완료 시각: {timer_value})")

            # 제어된 신호등 저장
            self._controlled_lights = nearby_lights

        except Exception as e:
            logging.error(f"신호등 제어 실패: {e}")
            import traceback
            traceback.print_exc()

    def _restore_traffic_lights_to_green(self):
        """Sub3 방식 완전 복제: 신호등을 초록불로 복구"""
        try:
            if not hasattr(self, '_controlled_lights') or not self._controlled_lights:
                return

            green_count = 0
            now = time.time()

            for light in self._controlled_lights:
                try:
                    if light and light.is_alive:
                        # 신호등 그룹의 모든 신호등 초록불로
                        group = light.get_group_traffic_lights() or [light]
                        for member in group:
                            # Sub3 방식: 단순히 상태만 변경 (freeze 사용 안함)
                            member.set_state(carla.TrafficLightState.Green)
                            member.set_green_time(self.light_green)
                            member.set_yellow_time(self.light_yellow)
                            member.set_red_time(self.light_red)
                            green_count += 1
                            # _tl_last 업데이트
                            self._tl_last[member.id] = (carla.TrafficLightState.Green, now)
                            logging.debug(f"신호등 ID {member.id} → 초록불")
                except Exception as e:
                    logging.warning(f"신호등 복구 실패: {e}")
                    continue

            logging.info(f"🚦 신호등 {green_count}개를 초록불로 복구 완료!")
            self.hud.notification("🚦 Traffic light: GREEN ✅", seconds=3.0)

        except Exception as e:
            logging.error(f"신호등 복구 실패: {e}")

    # === Sub3 방식: CSV 로깅 시스템 ===
    def _ensure_logging_open(self):
        """CSV 로깅 파일 열기 및 헤더 작성"""
        if self.csv_writer:
            return
        import csv, pathlib, datetime
        log_dir = pathlib.Path('./Logs')
        log_dir.mkdir(parents=True, exist_ok=True)
        csv_fp = log_dir / f'[sub4]_vehicle_data_{datetime.datetime.now():%Y%m%d_%H%M%S}.csv'
        self.csv_file = csv_fp.open('w', newline='')
        self.csv_writer = csv.writer(self.csv_file)
        self.csv_writer.writerow([
            'frame_id','simulation_timestamp','real_timestamp','steer','throttle','brake','speed',
            'velocity_x','velocity_y','velocity_z','acceleration_x','acceleration_y','acceleration_z',
            'weather_rain','light_state',
            'traffic_light_state',   # 0=Green,1=Red,2=Yellow,-1=Unknown
            'dist_to_tl_stop_wp_m',  # 신호등 정지선까지 거리
            'waypoint_x','waypoint_y','loc_x','loc_y','loc_z','yaw','pitch','roll',
            'lane_id','lane_type','is_junction','speed_limit',
            'collision_other_id','collision_impulse','lane_markings',
            'player_stopped','wiper_level',
            'lead_vehicle_id','lead_loc_x','lead_loc_y','lead_loc_z',
            'lead_vel_x','lead_vel_y','lead_vel_z','lead_speed_ms',
            'front_vehicle_stop','stop_task_start_time',
            'lane_invaded','lane_inv_types','lane_inv_colors','lane_inv_time'
        ])
        logging.info(f"📊 CSV 로깅 시작: {csv_fp}")

    def _pack_state(self, simulation_timestamp, t, vel, accel, speed_ms, rot, wp,
                    lane_id, lane_type, is_junc, speed_lim, control, rain,
                    light_state, tl_state_num, collision_data, lane_data,
                    player_stopped, wiper_level):
        """Sub3 방식: 상태 패킹"""
        lane_xy = (wp.transform.location.x, wp.transform.location.y) if wp else (0.0, 0.0)
        return {
            't': simulation_timestamp,
            'loc': (t.location.x, t.location.y, t.location.z),
            'ypr': (rot.yaw, rot.pitch, rot.roll),
            'vel': (vel.x, vel.y, vel.z),
            'acc': (accel.x, accel.y, accel.z),
            'speed_ms': speed_ms,
            'wp_xy': lane_xy,
            'lane_id': lane_id,
            'lane_type': lane_type,
            'is_junc': is_junc,
            'speed_lim': speed_lim,
            'ctrl': (control.steer, control.throttle, control.brake),
            'rain': rain,
            'light_state': light_state,
            'tl_state_num': tl_state_num,
            'collision': (collision_data['other_id'], collision_data['impulse']),
            'lane_mark': lane_data['markings'],
            'player_stopped': player_stopped,
            'wiper_level': wiper_level
        }

    def _lerp(self, a, b, alpha):
        """선형 보간"""
        return a + (b - a) * alpha

    def _lerp_tuple(self, a, b, alpha):
        """튜플 선형 보간"""
        return tuple(self._lerp(x, y, alpha) for x, y in zip(a, b))

    def _log_scenario_data(self):
        """Sub3 방식: 시나리오 데이터 CSV 로깅 (15 Hz 리샘플링)"""
        if not self.log_enabled:
            return

        try:
            # --- 기본 측정 ---
            snap = self.world.get_snapshot()
            frame_id = snap.frame
            simulation_timestamp = snap.timestamp.elapsed_seconds
            now_wall = time.time()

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

            # --- Distance to the traffic light stop waypoint (meters) ---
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
                    pass

            # 2) 폴백: 아직 트리거 범위 외라 tl_actor가 없거나 거리를 못 구했을 때
            if not math.isfinite(dist_to_stop_wp):
                if should_update_guess:
                    self._cached_tl_guess = _nearest_tl_stop_ahead(
                        t.location, t.get_forward_vector(), wp, max_dist=120.0, lateral_tol=4.0
                    )
                guess_d, guess_loc, _guess_light = self._cached_tl_guess
                if math.isfinite(guess_d) and guess_loc is not None:
                    stop_wp_xy = (guess_loc.x, guess_loc.y)
                    dist_to_stop_wp = guess_d

            # 선행 차량 급정지 감지 + 선행차 정보 추출 (2프레임마다)
            front_stop_now = 0
            ego_loc = t.location
            ego_fwd = t.get_forward_vector()
            lead = None
            lead_id, lead_loc, lead_vel3, lead_spd = -1, (float('nan'),)*3, (float('nan'),)*3, float('nan')

            if not hasattr(self, '_lead_detection_counter'):
                self._lead_detection_counter = 0
            self._lead_detection_counter += 1

            if self._lead_detection_counter % 2 == 0:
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
                lead = getattr(self, '_cached_lead', None)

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

            # 충돌/차선 월드 상태
            collision_data = getattr(self.world, 'collision_state', {'other_id': -1, 'impulse': 0.0})
            lane_data = getattr(self.world, 'lane_state', {'markings': ''})

            # 보조 플래그들
            player_stopped = 1 if speed_ms < 0.28 else 0
            wiper_level = getattr(getattr(self, 'controller', None), '_wiper_level', 0)

            # 상태 패킹
            state_cur = self._pack_state(
                simulation_timestamp, t, vel, acc, speed_ms, rot, wp,
                lane_id, lane_type, is_junc, speed_lim, control, rain,
                light_state, traffic_light_state_num, collision_data, lane_data,
                player_stopped, wiper_level
            )

            # 신호등/선행차 정보 추가
            state_cur['stop_wp_xy'] = stop_wp_xy
            state_cur['dist_to_stop_wp_m'] = dist_to_stop_wp
            state_cur['lead_id'] = lead_id
            state_cur['lead_loc'] = lead_loc
            state_cur['lead_vel'] = lead_vel3
            state_cur['lead_speed_ms'] = lead_spd

            # Initialize resampler anchors
            if self._next_log_t is None:
                self._next_log_t = simulation_timestamp
                self._prev_state = state_cur

            # Produce uniform 15 Hz samples
            if self._prev_state is not None:
                t0 = self._prev_state['t']
                t1 = state_cur['t']
                if t1 > t0 + 1e-9:
                    while self._next_log_t <= t1 + 1e-12:
                        alpha = 0.0 if t1 == t0 else max(0.0, min(1.0, (self._next_log_t - t0) / (t1 - t0)))

                        loc  = self._lerp_tuple(self._prev_state['loc'],   state_cur['loc'],   alpha)
                        ypr  = self._lerp_tuple(self._prev_state['ypr'],   state_cur['ypr'],   alpha)
                        vel3 = self._lerp_tuple(self._prev_state['vel'],   state_cur['vel'],   alpha)
                        acc3 = self._lerp_tuple(self._prev_state['acc'],   state_cur['acc'],   alpha)
                        spd  = self._lerp(self._prev_state['speed_ms'],    state_cur['speed_ms'], alpha)
                        wp2  = self._lerp_tuple(self._prev_state['wp_xy'], state_cur['wp_xy'], alpha)

                        steer, thr, brk = state_cur['ctrl']

                        # distance to TL stop waypoint at this interpolated pose
                        stop_dist = state_cur.get('dist_to_stop_wp_m', float('nan'))
                        if 'stop_wp_xy' in state_cur and not any(math.isnan(v) for v in state_cur['stop_wp_xy']):
                            try:
                                dx = loc[0] - state_cur['stop_wp_xy'][0]
                                dy = loc[1] - state_cur['stop_wp_xy'][1]
                                stop_dist = math.hypot(dx, dy)
                            except Exception:
                                pass

                        # Front vehicle sudden stop flag
                        fv_stop = 0
                        if self._front_stop_event_t_sim is not None:
                            if abs(self._next_log_t - self._front_stop_event_t_sim) <= (self._sample_dt * 0.5):
                                fv_stop = 1

                        # Lane invasion data processing
                        csv_lane_invaded = 0
                        csv_lane_types   = 'NA'
                        csv_lane_colors  = 'NA'
                        csv_lane_time    = 'NA'

                        # Prefer queue event
                        if getattr(self, '_lane_inv_queue', None) and self._lane_inv_queue:
                            _tsec, _types, _colors = self._lane_inv_queue.popleft()
                            csv_lane_invaded = 1
                            csv_lane_types   = '|'.join(_types)
                            csv_lane_colors  = '|'.join(_colors) if _colors else ''
                            csv_lane_time    = f'{_tsec:.3f}'
                        else:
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
                                if ls.get('dirty', False) and self._next_log_t >= ls.get('tsec', 0):
                                    ls['dirty'] = False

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

        except Exception as e:
            logging.error(f"CSV 로깅 오류: {e}")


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

        # 깜빡이 상태 변수
        self._left_blinker_on = False
        self._right_blinker_on = False
        self._left_button_prev = False
        self._right_button_prev = False

        # 와이퍼 상태 초기화
        self._wiper_level = 0  # 0: OFF, 1: ON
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
                    if not hasattr(world, '_start_count'):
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
                        # 좌측 깜빡이 토글 (Sub2와 동일)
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
                        # 우측 깜빡이 토글 (Sub2와 동일)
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
                self._parse_vehicle_wheel(world)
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
        # Sub2와 동일한 키보드 컨트롤 설정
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

    def _parse_vehicle_wheel(self, world):
        numAxes = self._joystick.get_numaxes()
        jsInputs = [float(self._joystick.get_axis(i)) for i in range(numAxes)]
        # print (jsInputs)
        jsButtons = [float(self._joystick.get_button(i)) for i in
                     range(self._joystick.get_numbuttons())]

        # Custom function to map range of inputs [1, -1] to outputs [0, 1] i.e 1 from inputs means nothing is pressed
        # Sub3 방식: 로그 함수 사용 (더 세밀한 제어)
        K1 = 0.5  # 0.55
        steerCmd = K1 * jsInputs[self._steer_idx]

        K2 = 1.4  # 1.6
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
        if jsButtons[14]:  # 위쪽 Paddle → Drive
            self._control.gear = 1
            self._control.reverse = False
        elif jsButtons[15]:  # 아래쪽 Paddle → Reverse
            self._control.gear = -1
            self._control.reverse = True

        # ---- Steering applies directly
        self._control.steer = steerCmd

        # ── 페달 데드존 적용
        raw_throttle = throttleCmd
        raw_brake = brakeCmd
        thr_off = (raw_throttle < self._throttle_deadzone)
        brk_off = (raw_brake    < self._brake_deadzone)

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

        if just_released and brk_off and world.scenario_started:
            # Hold current speed (clamped) or at least 20 km/h (creep preference)
            target = max(20.0, min(speed_kph, 60.0))
            self._coast_target_kph = target
            self._coast_hold_active = True
            self._coast_until_wall = now_wall + self._coast_hold_seconds

        # Cancel coast when user intervenes or timer ends
        if (not thr_off) or (not brk_off) or (now_wall > self._coast_until_wall):
            self._coast_hold_active = False

        inj = 0.0
        if self._coast_hold_active and world.scenario_started:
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
            and world.scenario_started):
            # 목표보다 느리거나(정지 포함) 후방으로 밀리면(언덕 롤백) 앞으로 밀어줌
            err_c = self._creep_target_kph - spd_signed_kph  # 전방 기준 오차
            if err_c > self._creep_deadband_kph:
                creep_inj = self._creep_min_throttle + self._creep_kp * err_c
                creep_inj = max(0.0, min(self._creep_max_throttle, creep_inj))
            # 정지 탈출 킥: 아주 느리면 잠깐 크게 밀어 초기 가속 확보
            if speed_kph < self._creep_kick_kph:
                creep_inj = max(creep_inj, self._creep_kick_throttle)

        # Final brake/throttle with both injections
        if not world.scenario_started:
            # 시작 전엔 차량을 고정(미세 노이즈 무시 + 살짝 브레이크)
            self._control.brake = max(raw_brake, 0.25)
            self._control.throttle = 0.0
        else:
            self._control.brake = raw_brake
            self._control.throttle = max(raw_throttle, inj, creep_inj)

        # Remember for next frame
        self._prev_throttle_raw = raw_throttle

        # 핸드브레이크
        self._control.hand_brake = bool(jsButtons[self._handbrake_idx])

        # 연습 모드: 가속/브레이크 페달 입력 감지 (현재 단계일 때만)
        if getattr(world, 'practice_mode', False):
            if raw_throttle > 0.3 and world.practice_step == 3:  # 3: Accelerator
                if not getattr(world, '_practice_accel_done', False):
                    world._practice_accel_done = True
                    print("✅ 연습: 가속 페달 완료")
            if raw_brake > 0.3 and world.practice_step == 4:  # 4: Brake
                if not getattr(world, '_practice_brake_done', False):
                    world._practice_brake_done = True
                    print("✅ 연습: 브레이크 완료")

    def _handle_blinker_toggle(self, world, jsButtons, button_index, side):
        """깜빡이 토글 처리 헬퍼 함수"""
        button_prev_attr = f'_{side}_button_prev'
        blinker_on_attr = f'_{side}_blinker_on'

        if jsButtons[button_index]:
            if not hasattr(self, button_prev_attr) or not getattr(self, button_prev_attr):
                # 토글 상태
                current_state = getattr(self, blinker_on_attr, False)
                setattr(self, blinker_on_attr, not current_state)

                # 다른 쪽 깜빡이 끄기
                other_side = 'right' if side == 'left' else 'left'
                setattr(self, f'_{other_side}_blinker_on', False)

                # 라이트 상태 설정
                if getattr(self, blinker_on_attr):
                    if side == 'left':
                        world.player.set_light_state(carla.VehicleLightState.LeftBlinker)
                        logging.info("왼쪽 깜빡이 ON")
                    else:
                        world.player.set_light_state(carla.VehicleLightState.RightBlinker)
                        logging.info("오른쪽 깜빡이 ON")
                else:
                    world.player.set_light_state(carla.VehicleLightState.NONE)
                    logging.info(f"{side} 깜빡이 OFF")

            setattr(self, button_prev_attr, True)
        else:
            setattr(self, button_prev_attr, False)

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

        # === 깜빡이/와이퍼 HUD 상태 (Sub1과 동일) ===
        self._blinker_left = False
        self._blinker_right = False
        self._blink_visible = True
        self._last_blink_toggle_ms = 0

        # === Sub2와 동일한 HUD 시스템 ===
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

        # === 와이퍼 아이콘 시스템 (Sub1과 동일) ===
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
            u'Heading:% 16.0f\N{DEGREE SIGN} % 2s' % (t.rotation.yaw, heading),
            'Location:% 20s' % ('(% 5.1f, % 5.1f)' % (t.location.x, t.location.y)),
            'GNSS:% 24s' % ('(% 2.6f, % 3.6f)' % (world.gnss_sensor.lat, world.gnss_sensor.lon)),
            'Height:  % 18.0f m' % t.location.z,
            '']

        # 내비게이션 정보 추가 (Sub2 방식)
        nav_info = getattr(world, 'nav_waypoint_info', '')
        if nav_info:
            self._info_text.append(f'Direction: {world.nav_direction}')
            self._info_text.append(f'Nav: {nav_info} | Distance: {world.nav_distance:.1f} m')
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
        # Sub1 방식: 차량 수 관련 정보 제거 (깔끔한 HUD)
        self._info_text += ['']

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

        # Sub1 방식: 깜빡이가 켜져 있을 때만 표시 (OFF는 표시 안함)
        if self._blinker_left and self._blinker_right:
            text = 'Indicator: HAZARD ' + ('◀▶' if self._blink_visible else '  ')
            self._info_text.append(text)
        elif self._blinker_left:
            text = 'Indicator: LEFT  ' + ('◀◀' if self._blink_visible else '  ')
            self._info_text.append(text)
        elif self._blinker_right:
            text = 'Indicator: RIGHT ' + ('▶▶' if self._blink_visible else '  ')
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

    def _load_wiper_icon(self):
        """와이퍼 아이콘 이미지 로드 (Sub1과 동일)"""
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
        """Sub1 방식: HUD에 깜빡이 아이콘 렌더링 (좌측/우측 화면 중앙)"""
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

            # 깜빡임 효과 (Sub1과 동일)
            if not hasattr(self, '_blinker_blink_last'):
                self._blinker_blink_last = time.time()
                self._blinker_icon_visible = True

            now = time.time()
            if now - self._blinker_blink_last > 0.5:  # 0.5초 간격으로 깜빡임
                self._blinker_icon_visible = not self._blinker_icon_visible
                self._blinker_blink_last = now

            if not self._blinker_icon_visible:
                return  # 깜빡이 꺼진 상태에서는 표시하지 않음

            # Sub1 방식: 화살표 색상 (초록색)
            arrow_color = (0, 255, 0)  # 밝은 초록색
            arrow_size = 30

            # 좌측 깜빡이 아이콘 (화면 좌측 중앙) - Sub1과 동일
            if left_blinker:
                left_x = 50
                left_y = display.get_height() // 2  # 화면 중앙 높이
                self._draw_arrow(display, left_x, left_y, arrow_size, arrow_color, "left")

            # 우측 깜빡이 아이콘 (화면 우측 중앙) - Sub1과 동일
            if right_blinker:
                right_x = display.get_width() - 50
                right_y = display.get_height() // 2  # 화면 중앙 높이
                self._draw_arrow(display, right_x, right_y, arrow_size, arrow_color, "right")

        except Exception as e:
            # 오류 발생 시 조용히 무시 (프로그램 중단 방지)
            pass

    def _draw_arrow(self, display, x, y, size, color, direction):
        """Sub1 방식: 화살표 그리기"""
        try:
            # 화살표 배경 (둥근 원) - Sub1과 동일
            bg_radius = size // 2 + 5
            bg_surface = pygame.Surface((bg_radius * 2, bg_radius * 2), pygame.SRCALPHA)
            pygame.draw.circle(bg_surface, (0, 0, 0, 120), (bg_radius, bg_radius), bg_radius)
            display.blit(bg_surface, (x - bg_radius, y - bg_radius))

            # 화살표 그리기 - Sub1과 동일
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

    def show_center_overlay(self, text, dim_alpha=160):
        """중앙 오버레이 표시 (Sub2/Sub3와 동일)"""
        self._center_text = text
        self._center_dim_alpha = int(dim_alpha)
        self._center_overlay_active = True

    def hide_center_overlay(self):
        """중앙 오버레이 숨김 (Sub1과 동일)"""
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

        # Sub3 방식: 월드에 충돌 정보 저장 (로깅용)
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

        # 2) Sub3 방식: CSV 로그용 - 시간/타입/색상 추출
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
        q = getattr(world, "_lane_inv_queue", None)
        if q is None:
            try:
                parent_world = parent.get_world()
                if parent_world != world:
                    q = getattr(parent_world, "_lane_inv_queue", None)
            except Exception:
                pass

        if q is not None:
            try:
                q.append((tsec, types, colors))
            except Exception:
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
            'latch_until': tsec + latch,
            'dirty': True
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
        client.set_timeout(2.0)

        # Town05 맵 로드
        client.load_world("Town05")

        # Sub3와 동일한 디스플레이 설정 (전체 화면 모드)
        display = pygame.display.set_mode(
            (0,0), pygame.FULLSCREEN)
        args.width, args.height = pygame.display.get_surface().get_size()

        hud = HUD(args.width, args.height)
        world = World(client.get_world(), hud, args.filter)
        controller = DualControl(world, args.autopilot)
        world.controller = controller  # 컨트롤러를 월드에 연결 (로깅용)

        clock = pygame.time.Clock()
        while True:
            clock.tick_busy_loop(60)
            if controller.parse_events(world, clock):
                return

            # === 연습 모드 처리 ===
            if getattr(world, 'practice_mode', False):
                # 연습 모드 진행 (차량 고정은 tick()에서 처리)
                world.check_practice_input()

            # === 시작 카운트다운 처리 (Sub1과 완전히 동일) ===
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

            # [NEW] 월드가 종료 요청하면 루프 탈출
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
        '--filter',
        metavar='PATTERN',
        default='vehicle.*',
        help='actor filter (default: "vehicle.*")')
    args = argparser.parse_args()

    args.width, args.height = [int(x) for x in args.res.split('x')]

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
