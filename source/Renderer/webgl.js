import { ImageMimeType } from "../gltf/image_mime_type.js";
import { isDecodedImageType } from "../ResourceLoader/image_decoders.js";

let GL = undefined;

/**
 * Per image index, the texture uploads ("textureIndex:linear") the materials need. When all of an
 * image's uploads are done, its CPU copy is released (see gltfWebGl.releaseUploadedImage).
 */
function collectPendingImageUploads(gltf) {
    const pending = new Map();
    for (const material of gltf.materials ?? []) {
        for (const info of material.textures ?? []) {
            const source = gltf.textures[info.index]?.source;
            if (source === undefined) {
                continue;
            }
            if (!pending.has(source)) {
                pending.set(source, new Set());
            }
            pending.get(source).add(`${info.index}:${info.linear}`);
        }
    }
    return pending;
}

class gltfWebGl {
    constructor(context) {
        this.context = context;
        if (GL === undefined) {
            GL = context;
        }
        // Texture bindings and sampler uniforms set while the renderer draws a pass; skipped
        // when unchanged (see trackBindings). Undefined: not tracked, always set.
        this.textureBindings = undefined;
        this.samplerUniforms = undefined;
        this.activeUnit = undefined;
        this.shaderIdentifiers = new WeakMap(); // WebGLShader -> name, for error messages
    }

    /**
     * Starts (true) or stops (false) skipping redundant texture binds. Only valid while all
     * texture binds go through bindTextureUnit, i.e. during the renderer's draw loops.
     */
    trackBindings(enabled) {
        this.textureBindings = enabled ? new Map() : undefined;
        this.samplerUniforms = enabled ? new Map() : undefined;
        this.activeUnit = undefined;
    }

    bindTextureUnit(unit, target, texture) {
        const bindings = this.textureBindings;
        if (bindings !== undefined) {
            const key = unit * 0x10000 + target;
            if (bindings.get(key) === texture) {
                return;
            }
            bindings.set(key, texture);
        }
        if (bindings === undefined || this.activeUnit !== unit) {
            this.context.activeTexture(GL.TEXTURE0 + unit);
            this.activeUnit = bindings === undefined ? undefined : unit;
        }
        this.context.bindTexture(target, texture);
    }

    setSamplerUniform(loc, unit) {
        const uniforms = this.samplerUniforms;
        if (uniforms !== undefined) {
            if (uniforms.get(loc) === unit) {
                return;
            }
            uniforms.set(loc, unit);
        }
        this.context.uniform1i(loc, unit);
    }

    loadWebGlExtensions() {
        let EXT_texture_filter_anisotropic = this.context.getExtension(
            "EXT_texture_filter_anisotropic"
        );
        if (EXT_texture_filter_anisotropic) {
            this.context.anisotropy = EXT_texture_filter_anisotropic.TEXTURE_MAX_ANISOTROPY_EXT;
            this.context.maxAnisotropy = this.context.getParameter(
                EXT_texture_filter_anisotropic.MAX_TEXTURE_MAX_ANISOTROPY_EXT
            );
            this.context.supports_EXT_texture_filter_anisotropic = true;
        } else {
            console.warn("Anisotropic filtering is not supported");
            this.context.supports_EXT_texture_filter_anisotropic = false;
        }
        this.context.supports_EXT_color_buffer_float = this.context.getExtension(
            "EXT_color_buffer_float"
        )
            ? true
            : false;
        this.context.supports_EXT_color_buffer_half_float =
            this.context.supports_EXT_color_buffer_float ||
            (this.context.getExtension("EXT_color_buffer_half_float") ? true : false);

        // Block-compressed formats used by DDS textures
        this.context.compressedTextureExtensions = {
            s3tc: this.context.getExtension("WEBGL_compressed_texture_s3tc"),
            s3tcSrgb: this.context.getExtension("WEBGL_compressed_texture_s3tc_srgb"),
            rgtc: this.context.getExtension("EXT_texture_compression_rgtc"),
            bptc: this.context.getExtension("EXT_texture_compression_bptc")
        };
    }

    /**
     * Returns the WebGL internal format for a block-compressed DDS format, or undefined if the
     * GPU does not support it. BC4 and BC5 have no sRGB variant and are always linear.
     */
    getCompressedInternalFormat(format, linear) {
        const ext = this.context.compressedTextureExtensions ?? {};
        switch (format) {
            case "BC1":
                return linear
                    ? ext.s3tc?.COMPRESSED_RGBA_S3TC_DXT1_EXT
                    : ext.s3tcSrgb?.COMPRESSED_SRGB_ALPHA_S3TC_DXT1_EXT;
            case "BC2":
                return linear
                    ? ext.s3tc?.COMPRESSED_RGBA_S3TC_DXT3_EXT
                    : ext.s3tcSrgb?.COMPRESSED_SRGB_ALPHA_S3TC_DXT3_EXT;
            case "BC3":
                return linear
                    ? ext.s3tc?.COMPRESSED_RGBA_S3TC_DXT5_EXT
                    : ext.s3tcSrgb?.COMPRESSED_SRGB_ALPHA_S3TC_DXT5_EXT;
            case "BC4":
                return ext.rgtc?.COMPRESSED_RED_RGTC1_EXT;
            case "BC5":
                return ext.rgtc?.COMPRESSED_RED_GREEN_RGTC2_EXT;
            case "BC5_SNORM":
                return ext.rgtc?.COMPRESSED_SIGNED_RED_GREEN_RGTC2_EXT;
            case "BC4_SNORM":
                return ext.rgtc?.COMPRESSED_SIGNED_RED_RGTC1_EXT;
            case "BC7":
                return linear
                    ? ext.bptc?.COMPRESSED_RGBA_BPTC_UNORM_EXT
                    : ext.bptc?.COMPRESSED_SRGB_ALPHA_BPTC_UNORM_EXT;
            default:
                return undefined;
        }
    }

    /**
     * Drops an image's CPU copy (block-compressed levels, decoded pixels or ImageBitmap) once all
     * texture uploads the materials need are done. Width, height, the compressed format and its
     * byte size are kept. MSFS packages otherwise keep ~2.3 GB of texture data in the JS heap.
     */
    releaseUploadedImage(gltf, imageIndex, textureInfo) {
        gltf.pendingImageUploads ??= collectPendingImageUploads(gltf);
        const pending = gltf.pendingImageUploads.get(imageIndex);
        if (pending === undefined) {
            return; // not a material's texture, e.g. joints or morph targets
        }
        pending.delete(`${textureInfo.index}:${textureInfo.linear}`);
        if (pending.size > 0) {
            return;
        }
        gltf.pendingImageUploads.delete(imageIndex);
        const image = gltf.images[imageIndex];
        const content = image?.image;
        if (content === undefined || content.released) {
            return;
        }
        if (content.compressed?.levels !== undefined) {
            content.compressed.byteLength = content.compressed.levels.reduce(
                (sum, level) => sum + level.data.byteLength,
                0
            );
            content.compressed.levels = undefined;
            content.released = true;
        } else if (isDecodedImageType(image.mimeType) && content.data !== undefined) {
            content.data = undefined;
            content.released = true;
        } else if (typeof ImageBitmap !== "undefined" && content instanceof ImageBitmap) {
            image.image = { width: content.width, height: content.height, released: true };
            content.close();
        }
    }

    // Uploads an image produced by ResourceLoader/image_decoders.js (DDS, TGA, TIFF).
    uploadDecodedImage(image, textureInfo, target) {
        const decoded = image.image;
        if (decoded.compressed !== undefined) {
            const { format, levels } = decoded.compressed;
            const internalFormat = this.getCompressedInternalFormat(format, textureInfo.linear);
            if (internalFormat === undefined) {
                console.warn(`${format} compressed textures are not supported by this GPU/browser`);
                return;
            }
            levels.forEach((level, index) =>
                this.context.compressedTexImage2D(
                    target,
                    index,
                    internalFormat,
                    level.width,
                    level.height,
                    0,
                    level.data
                )
            );
            // Compressed textures cannot generate mipmaps; restrict sampling to the stored levels.
            this.context.texParameteri(target, GL.TEXTURE_MAX_LEVEL, levels.length - 1);
            return;
        }
        const internalFormat =
            textureInfo.linear || GL.SRGB8_ALPHA8 === undefined ? GL.RGBA : GL.SRGB8_ALPHA8;
        this.context.texImage2D(
            target,
            image.miplevel,
            internalFormat,
            decoded.width,
            decoded.height,
            0,
            GL.RGBA,
            GL.UNSIGNED_BYTE,
            decoded.data
        );
    }

    setTexture(loc, gltf, textureInfo, texSlot) {
        if (loc === null) {
            return false;
        }
        const glTexture = this.getGlTexture(gltf, textureInfo);
        if (glTexture === undefined) {
            return false;
        }
        const gltfTex = gltf.textures[textureInfo.index];
        this.bindTextureUnit(texSlot, gltfTex.type, glTexture);
        this.setSamplerUniform(loc, texSlot);
        return this.uploadTextureData(gltf, textureInfo, glTexture, texSlot);
    }

    /**
     * Creates and uploads a texture info's GL texture (linear or sRGB variant) if that wasn't
     * done yet, e.g. right after loading (see gltfLoader.uploadDeferredImages).
     * @returns {boolean} whether the texture is ready
     */
    uploadTexture(gltf, textureInfo, texSlot = 0) {
        const glTexture = this.getGlTexture(gltf, textureInfo);
        return glTexture !== undefined && this.uploadTextureData(gltf, textureInfo, glTexture, texSlot);
    }

    /** The GL texture of a texture info's variant, created (not uploaded) on first use. */
    getGlTexture(gltf, textureInfo) {
        const gltfTex = gltf.textures[textureInfo.index];
        if (gltfTex === undefined) {
            return undefined;
        }

        const image = gltf.images[gltfTex.source];
        if (image === undefined || image.image === undefined) {
            return undefined;
        }

        if (
            (gltfTex.glTexture === undefined && textureInfo.linear) ||
            (gltfTex.glTextureSRGB === undefined && !textureInfo.linear)
        ) {
            if (
                (image.mimeType === ImageMimeType.KTX2 && image.image.compressed === undefined) ||
                image.mimeType === ImageMimeType.GLTEXTURE
            ) {
                // these image resources are directly loaded to a GPU resource by resource loader
                if (textureInfo.linear) {
                    gltfTex.glTexture = image.image;
                } else {
                    gltfTex.glTextureSRGB = image.image;
                }
            } else {
                // other images will be uploaded in a later step
                if (textureInfo.linear) {
                    gltfTex.glTexture = this.context.createTexture();
                } else {
                    gltfTex.glTextureSRGB = this.context.createTexture();
                }
            }
        }
        return textureInfo.linear ? gltfTex.glTexture : gltfTex.glTextureSRGB;
    }

    /** Uploads the image into the variant's GL texture unless done before. */
    uploadTextureData(gltf, textureInfo, glTexture, texSlot) {
        const gltfTex = gltf.textures[textureInfo.index];
        const image = gltf.images[gltfTex.source];
        if (
            (!gltfTex.initialized && textureInfo.linear) ||
            (!gltfTex.initializedSRGB && !textureInfo.linear)
        ) {
            // the upload below targets the texture bound to the active unit
            this.context.activeTexture(GL.TEXTURE0 + texSlot);
            this.context.bindTexture(gltfTex.type, glTexture);
            if (this.activeUnit !== undefined) {
                this.activeUnit = texSlot;
            }
            if (this.textureBindings !== undefined) {
                this.textureBindings.set(texSlot * 0x10000 + gltfTex.type, glTexture);
            }

            const gltfSampler = gltf.samplers[gltfTex.sampler];

            if (gltfSampler === undefined) {
                console.warn("Sampler is undefined for texture: " + textureInfo.index);
                return false;
            }

            if (image.image.released) {
                // a texture the materials don't list (see collectPendingImageUploads)
                if (!image.releaseWarned) {
                    image.releaseWarned = true;
                    console.warn(`Image ${gltfTex.source} was released after its upload and can't be used by texture ${textureInfo.index}`);
                }
                return false;
            }

            this.context.pixelStorei(GL.UNPACK_FLIP_Y_WEBGL, false);

            // upload images that are not directly loaded as GPU resource
            if (
                image.mimeType === ImageMimeType.PNG ||
                image.mimeType === ImageMimeType.JPEG ||
                image.mimeType === ImageMimeType.WEBP ||
                image.mimeType === ImageMimeType.HDR
            ) {
                // the check `GL.SRGB8_ALPHA8 === undefined` is needed as at the moment node-gles does not define the full format enum
                const internalformat =
                    textureInfo.linear || GL.SRGB8_ALPHA8 === undefined ? GL.RGBA : GL.SRGB8_ALPHA8;
                this.context.texImage2D(
                    image.type,
                    image.miplevel,
                    internalformat,
                    GL.RGBA,
                    GL.UNSIGNED_BYTE,
                    image.image
                );
            } else if (isDecodedImageType(image.mimeType) || image.image.compressed !== undefined) {
                // DDS/TGA/TIFF, and KTX2 files holding plain block-compressed data (MSFS)
                this.uploadDecodedImage(image, textureInfo, image.type);
            }

            this.setSampler(gltfSampler, gltfTex.type, textureInfo.generateMips);

            if (textureInfo.generateMips && image.image.compressed === undefined) {
                switch (gltfSampler.minFilter) {
                    case GL.NEAREST_MIPMAP_NEAREST:
                    case GL.NEAREST_MIPMAP_LINEAR:
                    case GL.LINEAR_MIPMAP_NEAREST:
                    case GL.LINEAR_MIPMAP_LINEAR:
                        this.context.generateMipmap(gltfTex.type);
                        break;
                    default:
                        break;
                }
            }

            if (textureInfo.linear) {
                gltfTex.initialized = true;
            } else {
                gltfTex.initializedSRGB = true;
            }
            this.releaseUploadedImage(gltf, gltfTex.source, textureInfo);
        }
        if (textureInfo.linear) {
            return gltfTex.initialized;
        }
        return gltfTex.initializedSRGB;
    }

    setIndices(gltf, accessorIndex) {
        let gltfAccessor = gltf.accessors[accessorIndex];

        if (gltfAccessor.glBuffer === undefined) {
            gltfAccessor.glBuffer = this.context.createBuffer();

            let data = gltfAccessor.getTypedView(gltf);

            if (data === undefined) {
                return false;
            }

            this.context.bindBuffer(GL.ELEMENT_ARRAY_BUFFER, gltfAccessor.glBuffer);
            this.context.bufferData(GL.ELEMENT_ARRAY_BUFFER, data, GL.STATIC_DRAW);
        } else {
            this.context.bindBuffer(GL.ELEMENT_ARRAY_BUFFER, gltfAccessor.glBuffer);
        }

        return true;
    }

    /**
     * @param {boolean} [isInteger] For an integer attribute of the shader. Integers read as floats
     *   work too, but Direct3D then compiles the vertex shader again at its first draw (~200 ms).
     */
    enableAttribute(gltf, attributeLocation, gltfAccessor, isInteger = false) {
        if (attributeLocation === null) {
            console.warn("Tried to access unknown attribute");
            return false;
        }

        if (gltfAccessor.glBuffer === undefined) {
            if (gltfAccessor.componentType === 5130) {
                throw new Error("64-bit float attributes are not supported in WebGL2");
            }
            gltfAccessor.glBuffer = this.context.createBuffer();

            let data = gltfAccessor.getTypedView(gltf);

            if (data === undefined) {
                return false;
            }

            this.context.bindBuffer(GL.ARRAY_BUFFER, gltfAccessor.glBuffer);
            this.context.bufferData(GL.ARRAY_BUFFER, data, GL.STATIC_DRAW);
        } else {
            this.context.bindBuffer(GL.ARRAY_BUFFER, gltfAccessor.glBuffer);
        }

        this.pointAttribute(attributeLocation, gltfAccessor, gltfAccessor.byteStride(gltf), 0, isInteger);

        return true;
    }

    /** Takes an attribute from the bound buffer, in the format of the accessor. */
    pointAttribute(attributeLocation, gltfAccessor, stride, offset, isInteger) {
        const components = gltfAccessor.getComponentCount(gltfAccessor.type);
        if (isInteger) {
            this.context.vertexAttribIPointer(
                attributeLocation,
                components,
                gltfAccessor.componentType,
                stride,
                offset
            );
        } else {
            this.context.vertexAttribPointer(
                attributeLocation,
                components,
                gltfAccessor.componentType,
                gltfAccessor.normalized,
                stride,
                offset
            );
        }
        this.context.enableVertexAttribArray(attributeLocation);
    }

    /**
     * Compiles without waiting for the result: browsers compile shaders in parallel until their
     * status is read. checkProgram reports errors.
     */
    compileShader(shaderIdentifier, isVert, shaderSource) {
        const shader = this.context.createShader(isVert ? GL.VERTEX_SHADER : GL.FRAGMENT_SHADER);
        this.context.shaderSource(shader, shaderSource);
        this.context.compileShader(shader);
        this.shaderIdentifiers.set(shader, shaderIdentifier);
        return shader;
    }

    /** Throws the errors of a shader that doesn't compile. */
    checkShader(shader) {
        const compiled = this.context.getShaderParameter(shader, GL.COMPILE_STATUS);

        if (!compiled) {
            const shaderIdentifier = this.shaderIdentifiers.get(shader);
            const shaderSource = this.context.getShaderSource(shader);
            // output surrounding source code
            let info = "";
            const messages = this.context.getShaderInfoLog(shader).split("\n");
            for (const message of messages) {
                const matches = message.match(/(WARNING|ERROR): ([0-9]*):([0-9]*):(.*)/i);
                if (matches && matches.length == 5) {
                    const lineNumber = parseInt(matches[3]) - 1;
                    const lines = shaderSource.split("\n");

                    info += `${matches[1]}: ${shaderIdentifier}+includes:${lineNumber}: ${matches[4]}`;

                    for (
                        let i = Math.max(0, lineNumber - 2);
                        i < Math.min(lines.length, lineNumber + 3);
                        i++
                    ) {
                        if (lineNumber === i) {
                            info += "->";
                        }
                        info += "\t" + lines[i] + "\n";
                    }
                } else {
                    info += message + "\n";
                }
            }

            throw new Error("Could not compile WebGL program '" + shaderIdentifier + "': " + info);
        }
    }

    /** Links without waiting for the result, see compileShader. */
    linkProgram(vertex, fragment) {
        let program = this.context.createProgram();
        this.context.attachShader(program, vertex);
        this.context.attachShader(program, fragment);
        this.context.linkProgram(program);
        return program;
    }

    /** Waits until the program is linked, and throws the errors if it or its shaders have any. */
    checkProgram(program) {
        if (!this.context.getProgramParameter(program, GL.LINK_STATUS)) {
            for (const shader of this.context.getAttachedShaders(program)) {
                this.checkShader(shader);
            }
            const info = this.context.getProgramInfoLog(program);
            throw new Error("Could not link WebGL program. \n\n" + info);
        }
    }

    //https://developer.mozilla.org/en-US/docs/Web/API/WebGL_API/Constants
    setSampler(
        gltfSamplerObj,
        type,
        generateMipmaps // TEXTURE_2D
    ) {
        if (generateMipmaps) {
            this.context.texParameteri(type, GL.TEXTURE_WRAP_S, gltfSamplerObj.wrapS);
            this.context.texParameteri(type, GL.TEXTURE_WRAP_T, gltfSamplerObj.wrapT);
        } else {
            this.context.texParameteri(type, GL.TEXTURE_WRAP_S, GL.CLAMP_TO_EDGE);
            this.context.texParameteri(type, GL.TEXTURE_WRAP_T, GL.CLAMP_TO_EDGE);
        }

        // If not mip-mapped, force to non-mip-mapped sampler.
        if (
            !generateMipmaps &&
            gltfSamplerObj.minFilter != GL.NEAREST &&
            gltfSamplerObj.minFilter != GL.LINEAR
        ) {
            if (
                gltfSamplerObj.minFilter == GL.NEAREST_MIPMAP_NEAREST ||
                gltfSamplerObj.minFilter == GL.NEAREST_MIPMAP_LINEAR
            ) {
                this.context.texParameteri(type, GL.TEXTURE_MIN_FILTER, GL.NEAREST);
            } else {
                this.context.texParameteri(type, GL.TEXTURE_MIN_FILTER, GL.LINEAR);
            }
        } else {
            this.context.texParameteri(type, GL.TEXTURE_MIN_FILTER, gltfSamplerObj.minFilter);
        }
        this.context.texParameteri(type, GL.TEXTURE_MAG_FILTER, gltfSamplerObj.magFilter);

        if (this.context.supports_EXT_texture_filter_anisotropic) {
            if (
                gltfSamplerObj.magFilter !== GL.NEAREST &&
                (gltfSamplerObj.minFilter === GL.NEAREST_MIPMAP_LINEAR ||
                    gltfSamplerObj.minFilter === GL.LINEAR_MIPMAP_LINEAR)
            ) {
                this.context.texParameterf(
                    type,
                    this.context.anisotropy,
                    this.context.maxAnisotropy
                ); // => 16xAF
            }
        }
    }
}

export { gltfWebGl, GL };
