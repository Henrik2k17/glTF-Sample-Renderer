class AnimatableProperty {
    static dirtyFlagList = []; // Collect all animatable properties with dirty flags set to true
    static changeCount = 0; // Increased with every change of any property, to keep what depends on them
    static resetAllDirtyFlags() {
        for (const prop of this.dirtyFlagList) {
            prop.dirty = false;
        }
        this.dirtyFlagList = [];
    }

    constructor(value) {
        this.restValue = value;
        this.animatedValue = null;
        this.dirty = false;
        this.markChanged();
    }

    markChanged() {
        AnimatableProperty.changeCount++;
        if (!this.dirty) {
            this.dirty = true;
            AnimatableProperty.dirtyFlagList.push(this);
        }
    }

    restAt(value) {
        if (value === this.restValue && typeof value !== "object") {
            return; // e.g. the camera's aspect ratio, set in every frame
        }
        this.markChanged();
        this.restValue = value;
    }

    animate(value) {
        this.markChanged();
        this.animatedValue = value;
    }

    rest() {
        if (this.animatedValue !== null) {
            this.markChanged();
            this.animatedValue = null;
        }
    }

    value() {
        return this.animatedValue ?? this.restValue;
    }

    isDefined() {
        return this.restValue !== undefined;
    }
}

const makeAnimatable = (object, json, properties) => {
    for (const property in properties) {
        object[property] = new AnimatableProperty(json[property] ?? properties[property]);
    }
};

export { AnimatableProperty, makeAnimatable };
