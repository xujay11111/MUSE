import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { RectAreaLightUniformsLib } from 'three/addons/lights/RectAreaLightUniformsLib.js';

class MuseThreeRenderer {
  constructor(containerId) {
    this.container = document.getElementById(containerId);
    if (!this.container) return;

    // Scene setup
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x0f0f2e); // Match existing dark UI background

    const width = this.container.clientWidth || 800;
    const height = this.container.clientHeight || 600;

    // Camera
    this.camera = new THREE.PerspectiveCamera(45, width / height, 0.1, 100);
    this.camera.position.set(0, 5, 8);

    // Renderer
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setSize(width, height);
    this.renderer.setPixelRatio(window.devicePixelRatio);
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    // Match Blender's Standard view transform more closely for preview.
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 0.82;
    if ('outputColorSpace' in this.renderer && THREE.SRGBColorSpace) {
      this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    } else if ('outputEncoding' in this.renderer && THREE.sRGBEncoding) {
      this.renderer.outputEncoding = THREE.sRGBEncoding;
    }
    this.container.appendChild(this.renderer.domElement);
    this.setupEnvironment();
    this.setupLights();

    // Controls
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.05;
    this.controls.maxPolarAngle = Math.PI / 2 + 0.1; // Don't allow camera to go far below ground

    // Loader
    this.loader = new GLTFLoader();
    this.currentModel = null;

    // Resize handler
    window.addEventListener('resize', this.onWindowResize.bind(this), false);

    // Start animation loop
    this.animate();
  }

  setupEnvironment() {
    const pmremGenerator = new THREE.PMREMGenerator(this.renderer);
    pmremGenerator.compileEquirectangularShader();
    const envRenderTarget = pmremGenerator.fromScene(new RoomEnvironment(), 0.04);
    this.scene.environment = envRenderTarget.texture;
    this.pmremGenerator = pmremGenerator;
    this.envRenderTarget = envRenderTarget;
  }

  setupLights() {
    RectAreaLightUniformsLib.init();

    this.lightRig = new THREE.Group();
    this.scene.add(this.lightRig);

    this.ambientLight = new THREE.AmbientLight(0xffffff, 0.12);
    this.lightRig.add(this.ambientLight);

    this.hemiLight = new THREE.HemisphereLight(0xffffff, 0xd8d6cc, 0.2);
    this.hemiLight.position.set(0, 20, 0);
    this.lightRig.add(this.hemiLight);

    this.sunTarget = new THREE.Object3D();
    this.scene.add(this.sunTarget);

    this.sunLight = new THREE.DirectionalLight(0xfff4e3, 1.35);
    this.sunLight.castShadow = true;
    this.sunLight.shadow.mapSize.width = 2048;
    this.sunLight.shadow.mapSize.height = 2048;
    this.sunLight.shadow.camera.near = 0.5;
    this.sunLight.shadow.camera.far = 60;
    this.sunLight.shadow.bias = -0.0005;
    this.sunLight.shadow.normalBias = 0.02;
    this.sunLight.target = this.sunTarget;
    this.lightRig.add(this.sunLight);

    this.areaLights = [];
    for (let i = 0; i < 9; i += 1) {
      const light = new THREE.RectAreaLight(0xfff4e6, 5.5, 12, 12);
      this.areaLights.push(light);
      this.lightRig.add(light);
    }

    this.updateLightRig(new THREE.Vector3(0, 1.5, 0), new THREE.Vector3(8, 3, 8));
  }

  updateLightRig(center, size) {
    const span = Math.max(size.x, size.z, 8);
    const fillRadius = span * 0.75;
    const lightHeight = Math.max(size.y * 1.8, 10);
    const topHeight = lightHeight + 2;
    const lookTarget = new THREE.Vector3(center.x, center.y + size.y * 0.15, center.z);

    this.sunLight.position.set(center.x, center.y + topHeight + 4, center.z + fillRadius * 0.15);
    this.sunTarget.position.copy(lookTarget);
    this.sunLight.shadow.camera.left = -span;
    this.sunLight.shadow.camera.right = span;
    this.sunLight.shadow.camera.top = span;
    this.sunLight.shadow.camera.bottom = -span;

    const positions = [
      [0, topHeight, 0],
      [fillRadius, lightHeight, fillRadius],
      [-fillRadius, lightHeight, fillRadius],
      [fillRadius, lightHeight, -fillRadius],
      [-fillRadius, lightHeight, -fillRadius],
      [0, lightHeight, fillRadius],
      [fillRadius, lightHeight, 0],
      [0, lightHeight, -fillRadius],
      [-fillRadius, lightHeight, 0],
    ];

    this.areaLights.forEach((light, index) => {
      const [x, y, z] = positions[index];
      light.position.set(center.x + x, center.y + y, center.z + z);
      light.lookAt(lookTarget);
      light.width = span * 0.9;
      light.height = span * 0.9;
    });
  }

  isLikelyReflectiveMaterial(material) {
    const name = (material.name || '').toLowerCase();
    return ['mirror', 'glass', 'chrome', 'steel', 'metal', 'silver', 'gold'].some((token) => name.includes(token));
  }

  normalizeMaterial(material) {
    if (!material || !material.isMeshStandardMaterial) return;

    if (typeof material.envMapIntensity === 'number') {
      material.envMapIntensity = Math.max(material.envMapIntensity, 0.55);
    }

    if (material.map && typeof material.roughness === 'number' && material.roughness <= 0.02 && !this.isLikelyReflectiveMaterial(material)) {
      material.roughness = 0.38;
    }

    if (material.map && typeof material.metalness === 'number' && material.metalness <= 0.02) {
      material.metalness = 0.0;
    }

    material.needsUpdate = true;
  }

  onWindowResize() {
    if (!this.container || !this.camera || !this.renderer) return;
    const width = this.container.clientWidth;
    const height = this.container.clientHeight;
    if (width === 0 || height === 0) return;

    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height);
  }

  animate() {
    requestAnimationFrame(this.animate.bind(this));
    if (this.controls) this.controls.update();
    if (this.renderer && this.scene && this.camera) {
      this.renderer.render(this.scene, this.camera);
    }
  }

  loadModel(url) {
    if (!url) return;

    // Show a quick loading state if we want to
    this.container.style.opacity = '0.5';

    this.loader.load(
      url,
      (gltf) => {
        // Recalculate size in case container was hidden during init
        this.onWindowResize();

        // Remove old model
        if (this.currentModel) {
          this.scene.remove(this.currentModel);
        }

        this.currentModel = gltf.scene;

        // Enable shadows
        this.currentModel.traverse((node) => {
          if (node.isMesh) {
            node.castShadow = true;
            node.receiveShadow = true;
            const materials = Array.isArray(node.material) ? node.material : [node.material];
            materials.forEach((material) => this.normalizeMaterial(material));
          }
        });

        this.scene.add(this.currentModel);

        // Auto-center camera to model bounding box
        const box = new THREE.Box3().setFromObject(this.currentModel);
        const center = box.getCenter(new THREE.Vector3());
        const size = box.getSize(new THREE.Vector3());

        // Update controls
        this.controls.target.copy(center);
        this.updateLightRig(center, size);

        // Look from an upper inner corner of the room looking at the center
        this.camera.position.set(
          center.x + (size.x / 2) * 0.8,
          center.y + (size.y / 2) * 0.8,
          center.z + (size.z / 2) * 0.8
        );
        this.camera.lookAt(center);
        this.camera.updateProjectionMatrix();

        this.container.style.opacity = '1';
        console.log('Successfully loaded GLB model');
      },
      (xhr) => {
        console.log((xhr.loaded / xhr.total * 100) + '% loaded');
      },
      (error) => {
        console.error('An error happened loading the GLB model:', error);
        this.container.style.opacity = '1';
        this.container.innerHTML = `<div style="color:red; padding: 20px; text-align: center;">Failed to load 3D model: ${url}</div>`;
      }
    );
  }
}

// Make globally available so app.js can use it
window.initThreeRenderer = () => {
  if (!window.threeRenderer) {
    window.threeRenderer = new MuseThreeRenderer('threed-container');
  }
};

window.loadThreeModel = (url) => {
  if (window.threeRenderer) {
    window.threeRenderer.loadModel(url);
  }
};
