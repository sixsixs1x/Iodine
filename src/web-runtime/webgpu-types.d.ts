declare global {
  type GPUTextureFormat = string;
  type GPUFeatureName = string;
  type GPUBlendFactor =
    | "zero"
    | "one"
    | "src"
    | "one-minus-src"
    | "src-alpha"
    | "one-minus-src-alpha"
    | "dst"
    | "one-minus-dst"
    | "dst-alpha"
    | "one-minus-dst-alpha"
    | "src-alpha-saturated"
    | "constant"
    | "one-minus-constant";
  type GPUBlendOperation = "add" | "subtract" | "reverse-subtract" | "min" | "max";
  type GPUCompareFunction =
    | "never"
    | "less"
    | "equal"
    | "less-equal"
    | "greater"
    | "not-equal"
    | "greater-equal"
    | "always";
  type GPUAddressMode = "clamp-to-edge" | "repeat" | "mirror-repeat";
  type GPUFilterMode = "nearest" | "linear";
  type GPUCullMode = "none" | "front" | "back";
  type GPUFrontFace = "ccw" | "cw";
  type GPUIndexFormat = "uint16" | "uint32";
  type GPUPrimitiveTopology =
    | "point-list"
    | "line-list"
    | "line-strip"
    | "triangle-list"
    | "triangle-strip";
  type GPUTextureViewDimension = "1d" | "2d" | "2d-array" | "cube" | "cube-array" | "3d";

  interface GPUColor {
    r: number;
    g: number;
    b: number;
    a: number;
  }

  interface GPUBufferDescriptor {
    size: number;
    usage: number;
    mappedAtCreation?: boolean;
  }

  interface EHGPUBuffer {
    readonly size: number;
    mapAsync(mode: number, offset?: number, size?: number): Promise<void>;
    getMappedRange(offset?: number, size?: number): ArrayBuffer;
    unmap(): void;
    destroy(): void;
  }
  type GPUBuffer = EHGPUBuffer;

  interface EHGPUTextureView {}
  type GPUTextureView = EHGPUTextureView;

  interface EHGPUTexture {
    readonly format: GPUTextureFormat;
    createView(desc?: {
      aspect?: "all" | "stencil-only" | "depth-only";
      dimension?: GPUTextureViewDimension;
      format?: GPUTextureFormat;
    }): EHGPUTextureView;
    destroy(): void;
  }
  type GPUTexture = EHGPUTexture;

  interface GPUSampler {}
  interface EHGPUBindGroup {}
  type GPUBindGroup = EHGPUBindGroup;
  interface EHGPUBindGroupLayout {}
  type GPUBindGroupLayout = EHGPUBindGroupLayout;
  interface GPUPipelineLayout {}

  interface GPUBindGroupLayoutEntry {
    binding: number;
    visibility: number;
    buffer?: { type?: "uniform" | "storage" | "read-only-storage"; hasDynamicOffset?: boolean };
    sampler?: { type?: "filtering" | "non-filtering" | "comparison" };
    texture?: { sampleType?: "float" | "unfilterable-float" | "depth" | "sint" | "uint"; viewDimension?: GPUTextureViewDimension; multisampled?: boolean };
  }

  interface GPUBindGroupEntry {
    binding: number;
    resource:
      | { buffer: EHGPUBuffer; offset?: number; size?: number }
      | EHGPUTextureView
      | GPUSampler;
  }

  interface GPUCompilationMessage {
    readonly message: string;
    readonly type: "error" | "warning" | "info";
    readonly lineNum: number;
    readonly linePos: number;
  }

  interface GPUCompilationInfo {
    readonly messages: ReadonlyArray<GPUCompilationMessage>;
  }

  interface EHGPUShaderModule {
    getCompilationInfo(): Promise<GPUCompilationInfo>;
  }
  type GPUShaderModule = EHGPUShaderModule;

  interface GPUColorTargetState {
    format: GPUTextureFormat;
    writeMask?: number;
    blend?: {
      color: { srcFactor: GPUBlendFactor; dstFactor: GPUBlendFactor; operation: GPUBlendOperation };
      alpha: { srcFactor: GPUBlendFactor; dstFactor: GPUBlendFactor; operation: GPUBlendOperation };
    };
  }

  type GPUStencilOperation =
    | "keep"
    | "zero"
    | "replace"
    | "invert"
    | "increment-clamp"
    | "decrement-clamp"
    | "increment-wrap"
    | "decrement-wrap";

  interface GPUStencilFaceState {
    compare?: GPUCompareFunction;
    failOp?: GPUStencilOperation;
    depthFailOp?: GPUStencilOperation;
    passOp?: GPUStencilOperation;
  }

  interface GPURenderPipelineDescriptor {
    layout: GPUPipelineLayout | "auto";
    vertex: {
      module: EHGPUShaderModule;
      entryPoint: string;
      buffers?: unknown[];
    };
    fragment?: {
      module: EHGPUShaderModule;
      entryPoint: string;
      targets: Array<GPUColorTargetState | null>;
    };
    primitive?: {
      topology?: GPUPrimitiveTopology;
      stripIndexFormat?: GPUIndexFormat;
      frontFace?: GPUFrontFace;
      cullMode?: GPUCullMode;
    };
    depthStencil?: {
      format: GPUTextureFormat;
      depthWriteEnabled?: boolean;
      depthCompare?: GPUCompareFunction;
      depthBias?: number;
      depthBiasSlopeScale?: number;
      depthBiasClamp?: number;
      stencilFront?: GPUStencilFaceState;
      stencilBack?: GPUStencilFaceState;
      stencilReadMask?: number;
      stencilWriteMask?: number;
    };
    multisample?: { count?: number; mask?: number; alphaToCoverageEnabled?: boolean };
  }

  interface EHGPURenderPipeline {
    getBindGroupLayout(index: number): EHGPUBindGroupLayout;
  }
  type GPURenderPipeline = EHGPURenderPipeline;

  interface GPURenderPassColorAttachment {
    view: EHGPUTextureView;
    clearValue?: GPUColor;
    loadOp: "clear" | "load";
    storeOp: "store" | "discard";
  }

  interface GPURenderPassDepthStencilAttachment {
    view: EHGPUTextureView;
    depthClearValue?: number;
    depthLoadOp?: "clear" | "load";
    depthStoreOp?: "store" | "discard";
    stencilClearValue?: number;
    stencilLoadOp?: "clear" | "load";
    stencilStoreOp?: "store" | "discard";
  }

  interface EHGPURenderPassEncoder {
    setPipeline(pipeline: EHGPURenderPipeline): void;
    setBindGroup(index: number, bindGroup: EHGPUBindGroup, dynamicOffsets?: Iterable<number>): void;
    setBindGroup(
      index: number,
      bindGroup: EHGPUBindGroup,
      dynamicOffsetsData: Uint32Array,
      dynamicOffsetsDataStart: number,
      dynamicOffsetsDataLength: number
    ): void;
    setVertexBuffer(slot: number, buffer: EHGPUBuffer, offset?: number, size?: number): void;
    setIndexBuffer(buffer: EHGPUBuffer, indexFormat: GPUIndexFormat, offset?: number, size?: number): void;
    setViewport(x: number, y: number, width: number, height: number, minDepth: number, maxDepth: number): void;
    setScissorRect(x: number, y: number, width: number, height: number): void;
    setBlendConstant(color: GPUColor): void;
    setStencilReference(reference: number): void;
    draw(vertexCount: number, instanceCount?: number, firstVertex?: number, firstInstance?: number): void;
    drawIndexed(indexCount: number, instanceCount?: number, firstIndex?: number, baseVertex?: number, firstInstance?: number): void;
    beginOcclusionQuery(queryIndex: number): void;
    endOcclusionQuery(): void;
    end(): void;
  }

  interface EHGPUCommandBuffer {}
  interface EHGPUQuerySet {
    destroy(): void;
  }

  interface EHGPUCommandEncoder {
    beginRenderPass(desc: {
      colorAttachments: GPURenderPassColorAttachment[];
      depthStencilAttachment?: GPURenderPassDepthStencilAttachment;
      occlusionQuerySet?: EHGPUQuerySet;
      timestampWrites?: { querySet: EHGPUQuerySet; beginningOfPassWriteIndex?: number; endOfPassWriteIndex?: number };
    }): EHGPURenderPassEncoder;
    resolveQuerySet(querySet: EHGPUQuerySet, firstQuery: number, queryCount: number, destination: EHGPUBuffer, destinationOffset: number): void;
    copyBufferToBuffer(src: EHGPUBuffer, srcOffset: number, dst: EHGPUBuffer, dstOffset: number, size: number): void;
    copyTextureToTexture(
      src: { texture: EHGPUTexture; mipLevel?: number; origin?: [number, number, number] },
      dst: { texture: EHGPUTexture; mipLevel?: number; origin?: [number, number, number] },
      size: [number, number] | [number, number, number]
    ): void;
    copyTextureToBuffer(
      src: { texture: EHGPUTexture; mipLevel?: number; origin?: [number, number, number] },
      dst: { buffer: EHGPUBuffer; bytesPerRow: number; rowsPerImage?: number },
      size: [number, number] | [number, number, number]
    ): void;
    finish(): EHGPUCommandBuffer;
  }

  interface EHGPUQueue {
    writeBuffer(
      buffer: EHGPUBuffer,
      bufferOffset: number,
      data: AllowSharedBufferSource,
      dataOffset?: number,
      size?: number
    ): void;
    writeTexture(
      destination: { texture: EHGPUTexture; mipLevel?: number; origin?: [number, number, number] },
      data: AllowSharedBufferSource,
      dataLayout: { offset?: number; bytesPerRow?: number; rowsPerImage?: number },
      size: [number, number] | [number, number, number]
    ): void;
    submit(buffers: EHGPUCommandBuffer[]): void;
    onSubmittedWorkDone(): Promise<void>;
  }

  interface GPUUncapturedErrorEvent extends Event {
    readonly error: { readonly message: string };
  }

  interface EHGPUDevice {
    pushErrorScope(filter: "validation" | "out-of-memory" | "internal"): void;
    popErrorScope(): Promise<{ readonly message: string } | null>;
    readonly queue: EHGPUQueue;
    addEventListener(type: "uncapturederror", listener: (ev: GPUUncapturedErrorEvent) => void): void;
    createShaderModule(desc: { code: string }): EHGPUShaderModule;
    createBuffer(desc: GPUBufferDescriptor): EHGPUBuffer;
    createTexture(desc: {
      size: [number, number] | [number, number, number];
      dimension?: "1d" | "2d" | "3d";
      format: string;
      usage: number;
      sampleCount?: number;
      mipLevelCount?: number;
    }): EHGPUTexture;
    createSampler(desc?: {
      addressModeU?: GPUAddressMode;
      addressModeV?: GPUAddressMode;
      addressModeW?: GPUAddressMode;
      magFilter?: GPUFilterMode;
      minFilter?: GPUFilterMode;
      mipmapFilter?: GPUFilterMode;
      lodMinClamp?: number;
      lodMaxClamp?: number;
      maxAnisotropy?: number;
    }): GPUSampler;
    createBindGroupLayout(desc: { entries: GPUBindGroupLayoutEntry[] }): EHGPUBindGroupLayout;
    createPipelineLayout(desc: { bindGroupLayouts: EHGPUBindGroupLayout[] }): GPUPipelineLayout;
    createRenderPipeline(desc: GPURenderPipelineDescriptor | Record<string, unknown>): EHGPURenderPipeline;
    createRenderPipelineAsync(desc: GPURenderPipelineDescriptor | Record<string, unknown>): Promise<EHGPURenderPipeline>;
    createBindGroup(desc: {
      layout: EHGPUBindGroupLayout;
      entries: GPUBindGroupEntry[];
    }): EHGPUBindGroup;
    createCommandEncoder(): EHGPUCommandEncoder;
    createQuerySet(desc: { type: "timestamp" | "occlusion"; count: number }): EHGPUQuerySet;
    destroy(): void;
  }
  type GPUDevice = EHGPUDevice;

  interface EHGPUAdapter {
    readonly features: ReadonlySet<string>;
    readonly limits: {
      readonly maxStorageBufferBindingSize: number;
      readonly maxBufferSize: number;
    };
    requestDevice(desc?: {
      requiredFeatures?: string[];
      requiredLimits?: Record<string, number>;
    }): Promise<EHGPUDevice>;
  }

  interface EHGPU {
    requestAdapter(opts?: { powerPreference?: "high-performance" | "low-power" }): Promise<EHGPUAdapter | null>;
    getPreferredCanvasFormat(): string;
  }

  interface EHGPUCanvasContext {
    configure(config: {
      device: EHGPUDevice;
      format: string;
      usage?: number;
      alphaMode?: "opaque" | "premultiplied";
    }): void;
    getCurrentTexture(): EHGPUTexture;
  }
  type GPUCanvasContext = EHGPUCanvasContext;

  interface Navigator {
    readonly gpu?: EHGPU;
  }
  interface WorkerNavigator {
    readonly gpu?: EHGPU;
  }
  interface Atomics {
    waitAsync(
      typedArray: Int32Array,
      index: number,
      value: number,
      timeout?: number
    ): { async: false; value: "not-equal" | "timed-out" } | { async: true; value: Promise<"ok" | "timed-out"> };
  }
  const GPUBufferUsage: {
    readonly MAP_READ: number;
    readonly COPY_SRC: number;
    readonly COPY_DST: number;
    readonly INDEX: number;
    readonly VERTEX: number;
    readonly UNIFORM: number;
    readonly STORAGE: number;
    readonly QUERY_RESOLVE: number;
  };
  const GPUTextureUsage: {
    readonly COPY_SRC: number;
    readonly COPY_DST: number;
    readonly TEXTURE_BINDING: number;
    readonly RENDER_ATTACHMENT: number;
  };
  const GPUShaderStage: {
    readonly VERTEX: number;
    readonly FRAGMENT: number;
    readonly COMPUTE: number;
  };
  const GPUMapMode: {
    readonly READ: number;
  };
}

export {};
