package com.shadowbar.app

import android.app.Application
import com.shadowbar.app.service.EngineCoordinator

class ShadowBarApp : Application() {
    override fun onCreate() {
        super.onCreate()
        EngineCoordinator.init(this)
    }

    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        if (level >= TRIM_MEMORY_RUNNING_LOW) {
            EngineCoordinator.onMemoryPressure()
        }
    }
}
