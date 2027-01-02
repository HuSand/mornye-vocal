import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:mornye/services/vocal_separation.dart';

void main() {
  testWidgets('a missing library is a failed call, not a crash', (
    tester,
  ) async {
    await expectLater(
      VocalSeparation.state(),
      throwsA(
        isA<PlatformException>().having(
          (error) => error.code,
          'code',
          'vocal_library_missing',
        ),
      ),
    );
  }, variant: TargetPlatformVariant.only(TargetPlatform.windows));
}
