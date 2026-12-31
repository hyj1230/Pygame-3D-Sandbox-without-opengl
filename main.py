import sys
import pygame
import threading as thr
import time


pygame.init()
screen = pygame.display.set_mode((600, 600), pygame.RESIZABLE)
clock = pygame.time.Clock()
font = pygame.font.Font('data/unifont.otf', 30)


from window import Window
from IDU_2d import embedded as IDU_2d


window = Window(screen)
IS_COMPILE = False


def compile_thread():
    global IS_COMPILE
    window.initialize(452692)  # 生成地形
    window.compile_aot()  # 编译 numba 函数
    IS_COMPILE = True


def start_animation():
    tt = thr.Thread(target=compile_thread, args=(), name="T2")
    tt.start()

    logo = pygame.image.load('data/logo.png').convert_alpha()
    prompt = [font.render('代码正在编译中' + i * '.', True, (0,) * 3) for i in range(1, 4)]

    while not IS_COMPILE:
        FPS = str(round(clock.get_fps()))
        pygame.display.set_caption('fps:' + FPS)
        pygame_events = pygame.event.get()
        for event in pygame_events:
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.VIDEORESIZE:
                pass
        screen.fill((227, 255, 254))
        cx, cy = screen.get_rect().center
        _prompt = prompt[int(time.time() * 2) % 3]
        screen.blit(logo, logo.get_rect(center=(cx, cy - 30)))
        screen.blit(_prompt, _prompt.get_rect(center=(cx, cy + 170)))
        pygame.display.flip()
        clock.tick(60)


def main():
    while 1:
        FPS = str(round(clock.get_fps()))
        pygame.display.set_caption('fps:' + FPS)
        pygame_events = pygame.event.get()
        for event in pygame_events:
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.VIDEORESIZE:
                pass

        screen.fill((round(0.5*255), round(0.69*255), round(1.0*255)))
        mouse_pos_screen = window.hit_test_screen()
        events_2d = pygame_events
        events_3d = pygame_events
        if window.keyboard_toggle_fallback:
            on_2d_screen = (0 <= mouse_pos_screen[0] < IDU_2d.SCW_px and
                            0 <= mouse_pos_screen[1] < IDU_2d.SCH_px)
            if on_2d_screen:
                events_3d = [
                    event for event in pygame_events
                    if not (
                        (event.type in (pygame.KEYDOWN, pygame.KEYUP) and
                         getattr(event, 'key', None) != pygame.K_ESCAPE) or
                        (event.type == pygame.MOUSEBUTTONDOWN and
                         getattr(event, 'button', None) in (4, 5))
                    )
                ]
                window.release_keyboard_toggles()
            else:
                events_2d = []
        IDU_2d.next(events_2d, mouse_pos_screen)
        window.handle_event(events_3d, mouse_pos_screen)
        window.update()
        window.on_draw(IDU_2d.screen)

        pygame.display.flip()
        clock.tick(114514)


if __name__ == '__main__':
    start_animation()
    main()
