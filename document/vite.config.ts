import {defineConfig} from 'vite';


export default defineConfig(({mode}) => {
    return {
        base: mode == 'production' ? '/reinforce_learning_basic' : '/',
        // 알고리즘을 필요할 때만 불러오려면 worker도 ES 모듈이어야 한다.
        worker: {format: 'es'},
        // 미리 묶으면 옆에 있는 .wasm 파일을 찾지 못한다.
        optimizeDeps: {exclude: ['@mujoco/mujoco']},
        server: {
            host: true,
            port: 3000,
            fs: {
                // 알고리즘 페이지가 저장소의 python/ 소스와 configs/를 ?raw 로 import 한다.
                // '..' 은 vite root(document/) 기준 저장소 루트다.
                allow: ['..']
            }
        }
    }
});
