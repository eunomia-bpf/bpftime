public final class JavaJniTest {
    private static native void run(int command);

    public static void main(String[] args) {
        System.load(args[0]);
        for (int mode : new int[] {0, 8, 16}) {
            run(mode);
            for (int i = 0; i < 50000; ++i) {
                if (i % 10000 == 0) System.gc();
                Object value = i % 4 == 0 ? null : new Object();
                try {
                    value.hashCode();
                    run(1);
                } catch (NullPointerException expected) {
                    run(1);
                }
            }
            run(-50000);
        }
        System.out.println("OpenJDK JNI passed");
    }
}
